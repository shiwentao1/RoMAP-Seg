"""Experiment 07: Zero-shot cross-modality transfer to LIDC-IDRI CT (patient-disjoint, area-ranked A0..A3)."""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from romap_seg.paths import REPORT_DIR, setup_runtime

setup_runtime(chdir_legacy=True)

from romap_seg.baselines import run_fcomb_lastlayer_ft
from romap_seg.eval_core import (
    BASIS_SPECS,
    K_LIST,
    N_EPISODES,
    _make_uniform_w,
    build_agnostic_bases,
    make_lam_vec,
    run_fcomb_fewshot_ft,
    solve_convex_map_newton,
    solve_convex_map_seen_chunked,
)
from romap_seg.metrics import (
    _surface_metrics_worker,
    compute_dice_per_case,
    compute_roi_ece_and_brier,
    paired_stats_summary,
)

import multiprocessing as mp
import os
import sys
import time
import numpy as np
import torch



from configs.config import Config
from dataloader.data_loader import DatasetSpliter
from dataloader.utils import preprocess_func, ranking
from lib.DPersona import DPersona
from lib.UCSPersona import UCSPersona

OUT_REPORT = os.path.join(REPORT_DIR, "07_lidc_ct_transfer.txt")
LOCKED_LA = 0.8
LOCKED_LB = 0.2
LOCKED_LV = 1.5
PHYSICS5_CH = BASIS_SPECS["Physics5"]
B0_CH = BASIS_SPECS["B0_Global2"]
LIDC_FOLDS = [0, 1, 2, 3]


def load_lidc_stage1_net(ckpt_path, use_ddc):
    """Loads 1-channel LIDC Stage-I weights (Vanilla or DDC) cleanly into UCSPersona."""
    net = UCSPersona(
        input_channels=1,
        num_classes=1,
        latent_dim=6,
        no_convs_fcomb=4,
        num_experts=4,
        reg_factor=1e-5,
        original_backbone=False,
        use_ddc=use_ddc,
        arch="ucsp_full",
        tau_0=0.12,
    )
    net.load_stage1_weights(ckpt_path, map_location="cpu")
    net.cuda().eval()
    return net


def precompute_lidc_indices_cache(net, dataset, indices, batch_size=64):
    """
    Faithfully matches `data_preprocess(..., training=False)` per-item
    (`preprocess_func(..., augmentation=False)` + `ranking(..., is_rank=True)`),
    then extracts frozen Stage-I rulers in batches of 64.
    """
    patches, masks_list, pids = [], [], []
    for idx in indices:
        img_np, m_np_list, uid = dataset[idx]
        p_t, m_l = preprocess_func(
            img_np.astype("uint8"), [m.astype("uint8") for m in m_np_list], augmentation=False
        )
        m_ranked = ranking(m_l, is_rank=True)
        assert p_t.shape == (1, 1, 128, 128), f"Unexpected p_t shape {p_t.shape}"
        assert m_ranked.shape == (1, 4, 128, 128), f"Unexpected m_ranked shape {m_ranked.shape}"
        patches.append(p_t)
        masks_list.append(m_ranked)
        pids.append(uid.split("_")[0])

    all_p = torch.cat(patches, dim=0)
    all_m = torch.cat(masks_list, dim=0)
    imgs_l, phi_l, w_l, roi_l, pm_l, um_l, feats_l, mu_l, sig_l = (
        [], [], [], [], [], [], [], [], []
    )
    with torch.no_grad():
        for i0 in range(0, all_p.shape[0], batch_size):
            i1 = min(i0 + batch_size, all_p.shape[0])
            pt = all_p[i0:i1]
            out = build_agnostic_bases(net, pt.cuda())
            imgs_l.append(pt.cpu())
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
        "masks": all_m,
        "phi11": torch.cat(phi_l, dim=0),
        "w_hat": torch.cat(w_l, dim=0),
        "roi_bin": torch.cat(roi_l, dim=0),
        "p_mean": torch.cat(pm_l, dim=0),
        "u_map": torch.cat(um_l, dim=0),
        "feats": torch.cat(feats_l, dim=0),
        "mu": torch.cat(mu_l, dim=0),
        "sigma": torch.cat(sig_l, dim=0),
        "pids": np.array(pids),
    }


def compute_lidc_stratified_metrics(probs, gts, roi_masks, pids, pool, thresh=0.5, level_idx=None):
    """
    Computes:
      - overall_dice: D-Persona standard 2D Dice (0/0 -> 1.0)
      - nonempty_dice, nonempty_hd95, nonempty_nsd2: strictly over GT > 0 slices
      - empty_fpr, empty_fp_px: strictly over GT == 0 slices
      - patient3d_dice: 3D TP/FP/FN aggregated per patient PID & level
      - roi_ece, roi_brier: over ROI mask
      - case_ne_dice: (N,) case-level mean Dice across `level_idx` (or all) for paired tests (nan where all empty)
      - per_level_ne_dice, per_level_all_dice
    """
    if level_idx is not None:
        probs = probs[:, level_idx]
        gts = gts[:, level_idx]

    N, R, H, W = probs.shape
    pb = (probs > thresh).float()
    gb = (gts > 0.5).float()

    inter = (pb * gb).sum(dim=(-2, -1)).cpu().numpy()
    psum = pb.sum(dim=(-2, -1)).cpu().numpy()
    gsum = gb.sum(dim=(-2, -1)).cpu().numpy()
    denom = psum + gsum
    dice_mat = np.where(denom > 0, (2.0 * inter) / np.maximum(denom, 1e-8), 1.0)

    ne_mask = gsum > 0.5
    em_mask = ~ne_mask

    overall_dice = float(dice_mat.mean())
    ne_dice = float(dice_mat[ne_mask].mean()) if ne_mask.any() else 0.0
    per_level_all = [float(dice_mat[:, r].mean()) for r in range(R)]
    per_level_ne = [float(dice_mat[ne_mask[:, r], r].mean()) if ne_mask[:, r].any() else 0.0 for r in range(R)]

    empty_fpr = float((psum[em_mask] > 0.5).mean()) if em_mask.any() else 0.0
    empty_fp_px = float(psum[em_mask].mean()) if em_mask.any() else 0.0

    # Patient-aggregated 3D Dice
    uniq_pids = np.unique(pids)
    p3d_vals = []
    for pid in uniq_pids:
        pm = pids == pid
        for r in range(R):
            i_sum = inter[pm, r].sum()
            d_sum = denom[pm, r].sum()
            p3d_vals.append((2.0 * i_sum / d_sum) if d_sum > 0 else 1.0)
    patient3d_dice = float(np.mean(p3d_vals))

    # Surface metrics strictly on non-empty GT pairs
    pb_np = pb.cpu().numpy().astype(bool)
    gb_np = gb.cpu().numpy().astype(bool)
    ne_coords = np.argwhere(ne_mask)
    if len(ne_coords) > 0:
        pairs = [(pb_np[i, r], gb_np[i, r]) for i, r in ne_coords]
        s_vals = np.array(list(pool.map(_surface_metrics_worker, pairs, chunksize=64)), dtype=np.float64)
        ne_hd95 = float(s_vals[:, 0].mean())
        ne_nsd2 = float(s_vals[:, 2].mean())
    else:
        ne_hd95, ne_nsd2 = 0.0, 1.0

    roi_ece, roi_brier = compute_roi_ece_and_brier(probs, gts, roi_masks)
    return {
        "overall_dice": overall_dice,
        "ne_dice": ne_dice,
        "ne_hd95": ne_hd95,
        "ne_nsd2": ne_nsd2,
        "empty_fpr": empty_fpr,
        "empty_fp_px": empty_fp_px,
        "patient3d_dice": patient3d_dice,
        "roi_ece": roi_ece,
        "roi_brier": roi_brier,
        "per_level_all": per_level_all,
        "per_level_ne": per_level_ne,
        "dice_mat": dice_mat,
        "ne_mask": ne_mask,
    }


def eval_lidc_backbone(backbone_name, stage1_pattern, dp2_pattern, spliter, pool, seed=1337):
    lines = [
        "\n" + "=" * 98,
        f"BACKBONE: {backbone_name} | Zero-Shot Cup Priors (la={LOCKED_LA}, lb={LOCKED_LB}, lv={LOCKED_LV})",
        "=" * 98,
    ]
    full_methods = ["0-shot Consensus"] + (["DPersona2_LIDC"] if dp2_pattern else []) + ["B0_Global2", "Physics5_UniformW", "Physics5"]
    fs_methods = ["Fcomb-LastLayer-FT", "Fcomb-Full-FT", "B0_Global2", "Physics5"]

    full_agg = {m: [] for m in full_methods}
    fs_agg_all4 = {k: {m: [] for m in fs_methods} for k in K_LIST}
    fs_agg_a0a3 = {k: {m: [] for m in fs_methods} for k in K_LIST}
    cons_fs_all4, cons_fs_a0a3 = [], []
    support_empty_rates = {k: [] for k in K_LIST}

    for f in LIDC_FOLDS:
        sp = spliter.splits[f]
        sub_idx, val_idx, tst_idx = sp["subtrain_index"], sp["val_index"], sp["test_index"]

        # Patient-level disjointness assertion
        sub_pids = {spliter.train_dataset.series_uid[i].split("_")[0] for i in sub_idx}
        val_pids = {spliter.train_dataset.series_uid[i].split("_")[0] for i in val_idx}
        tst_pids = {spliter.test_dataset.series_uid[i].split("_")[0] for i in tst_idx}
        assert sub_pids.isdisjoint(tst_pids), f"Leakage in fold {f}: sub & test overlap!"
        assert val_pids.isdisjoint(tst_pids), f"Leakage in fold {f}: val & test overlap!"

        s1_net = load_lidc_stage1_net(stage1_pattern.format(f=f), "UGS" in stage1_pattern)
        sub_cache = precompute_lidc_indices_cache(s1_net, spliter.train_dataset, sub_idx)
        tst_cache = precompute_lidc_indices_cache(s1_net, spliter.test_dataset, tst_idx)

        tst_gts = tst_cache["masks"]       # (N_tst, 4, H, W)
        tst_roi = tst_cache["roi_bin"]
        tst_pids_arr = tst_cache["pids"]
        tst_phi = tst_cache["phi11"].cuda()
        tst_feats = tst_cache["feats"].cuda()
        tst_mu = tst_cache["mu"].cuda()

        sup_phi = sub_cache["phi11"].cuda()
        sup_wh = sub_cache["w_hat"].cuda()
        sup_wu = _make_uniform_w(sup_wh)
        sup_msks = sub_cache["masks"].cuda()
        sup_feats = sub_cache["feats"].cuda()
        sup_mu = sub_cache["mu"].cuda()
        y_sup_full = sup_msks.permute(1, 0, 2, 3).contiguous()  # (4, N_sup, H, W)

        if f == 0:
            em_rates = [(tst_gts[:, r].sum(dim=(-2, -1)) <= 0.5).float().mean().item() * 100.0 for r in range(4)]
            lines.append(
                f"  [Data Integrity Fold 0] sub_pids={len(sub_pids)} ({len(sub_idx)} slices), "
                f"tst_pids={len(tst_pids)} ({len(tst_idx)} slices), empty_GT% [A0..A3]={np.round(em_rates, 1)}"
            )

        # --- Eval 2A: Full Subtrain Operating-Point Adaptation ---
        p0 = tst_cache["p_mean"].expand(-1, 4, -1, -1)
        m0 = compute_lidc_stratified_metrics(p0, tst_gts, tst_roi, tst_pids_arr, pool)
        full_agg["0-shot Consensus"].append((m0, 0.0))

        if dp2_pattern:
            dp2 = DPersona(
                input_channels=1, num_classes=1, num_filters=[16, 32, 64, 128, 256],
                latent_dim=6, no_convs_fcomb=4, num_experts=4, reg_factor=1e-5, original_backbone=False,
            )
            ck2 = torch.load(dp2_pattern.format(f=f), map_location="cpu")
            sd2 = ck2["model"] if isinstance(ck2, dict) and "model" in ck2 else ck2
            dp2.load_state_dict(sd2, strict=False)
            dp2.cuda().eval()
            torch.manual_seed(seed + f)
            dp_l = []
            with torch.no_grad():
                for i0 in range(0, tst_cache["imgs"].shape[0], 32):
                    i1 = min(i0 + 32, tst_cache["imgs"].shape[0])
                    dp_l.append(torch.sigmoid(dp2.test_step(tst_cache["imgs"][i0:i1].cuda(), sample_num=100)).cpu())
            p_dp2 = torch.cat(dp_l, dim=0)
            full_agg["DPersona2_LIDC"].append((compute_lidc_stratified_metrics(p_dp2, tst_gts, tst_roi, tst_pids_arr, pool), 0.0))
            del dp2

        for mname, ch_idx, lv_val, use_unif in [
            ("B0_Global2", B0_CH, 0.0, False),
            ("Physics5_UniformW", PHYSICS5_CH, LOCKED_LV, True),
            ("Physics5", PHYSICS5_CH, LOCKED_LV, False),
        ]:
            lam_vec = make_lam_vec(ch_idx, LOCKED_LA, LOCKED_LB, lv_val, device="cuda")
            w_use = sup_wu if use_unif else sup_wh
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                th_r = solve_convex_map_seen_chunked(sup_phi[:, ch_idx], w_use, y_sup_full, lam_vec)
            torch.cuda.synchronize()
            ms_r = ((time.perf_counter() - t0) * 1000.0) / 4.0
            with torch.no_grad():
                pr = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th_r, tst_phi[:, ch_idx])).cpu()
            full_agg[mname].append((compute_lidc_stratified_metrics(pr, tst_gts, tst_roi, tst_pids_arr, pool), ms_r))

        # --- Eval 2B: Few-Shot Fixed Support (K=1,2,3,5, 20 episodes) ---
        cons_fs_all4.append(m0)
        cons_fs_a0a3.append(compute_lidc_stratified_metrics(p0, tst_gts, tst_roi, tst_pids_arr, pool, level_idx=[0, 3]))
        n_sup = sup_phi.shape[0]
        sup_em = (sup_msks.sum(dim=(-2, -1)) <= 0.5).cpu().numpy()  # (N_sup, 4)

        for k in K_LIST:
            ep_indices = [
                np.random.RandomState(seed + ep * 101 + f).choice(n_sup, size=k, replace=(n_sup < k)).tolist()
                for ep in range(N_EPISODES)
            ]
            support_empty_rates[k].append(float(sup_em[np.array(ep_indices)].mean() * 100.0))
            ep_idx_t = torch.tensor(ep_indices, device="cuda", dtype=torch.long)
            idx_rep = ep_idx_t.repeat(4, 1)
            y_k = torch.cat([sup_msks[:, r][ep_idx_t] for r in range(4)], dim=0)

            for mname, ch_idx, lv_val in [("B0_Global2", B0_CH, 0.0), ("Physics5", PHYSICS5_CH, LOCKED_LV)]:
                lam_vec = make_lam_vec(ch_idx, LOCKED_LA, LOCKED_LB, lv_val, device="cuda")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    th, _ = solve_convex_map_newton(sup_phi[:, ch_idx][idx_rep], sup_wh[idx_rep], y_k, lam_vec)
                torch.cuda.synchronize()
                ms_r = ((time.perf_counter() - t0) * 1000.0) / (N_EPISODES * 4)
                th_re = th.reshape(4, N_EPISODES, len(ch_idx))
                for ep in range(N_EPISODES):
                    with torch.no_grad():
                        pr = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th_re[:, ep], tst_phi[:, ch_idx])).cpu()
                    m_all4 = compute_lidc_stratified_metrics(pr, tst_gts, tst_roi, tst_pids_arr, pool)
                    m_a0a3 = compute_lidc_stratified_metrics(pr, tst_gts, tst_roi, tst_pids_arr, pool, level_idx=[0, 3])
                    fs_agg_all4[k][mname].append((m_all4, ms_r))
                    fs_agg_a0a3[k][mname].append((m_a0a3, ms_r))

            for mname, ft_fn in [("Fcomb-LastLayer-FT", run_fcomb_lastlayer_ft), ("Fcomb-Full-FT", run_fcomb_fewshot_ft)]:
                for ep in range(N_EPISODES):
                    c_idx = ep_indices[ep]
                    pr_l, ms_l = [], []
                    for r in range(4):
                        pr_r, ms_r = ft_fn(
                            s1_net.fcomb, sup_feats[c_idx], sup_mu[c_idx], sup_wh[c_idx],
                            sup_msks[c_idx, r], tst_feats, tst_mu
                        )
                        pr_l.append(pr_r)
                        ms_l.append(ms_r)
                    pr = torch.cat(pr_l, dim=1)
                    ms_ep = float(np.mean(ms_l))
                    fs_agg_all4[k][mname].append((compute_lidc_stratified_metrics(pr, tst_gts, tst_roi, tst_pids_arr, pool), ms_ep))
                    fs_agg_a0a3[k][mname].append((compute_lidc_stratified_metrics(pr, tst_gts, tst_roi, tst_pids_arr, pool, level_idx=[0, 3]), ms_ep))

        del s1_net
        print(f"Finished LIDC {backbone_name} fold {f}", flush=True)

    # Summarize Full-Subtrain Table
    lines.append("\n[Eval 2A: Full-Subtrain Operating-Point Adaptation across 4 Folds (A0..A3)]")
    for m in full_methods:
        ms = [x[0] for x in full_agg[m]]
        lat = float(np.mean([x[1] for x in full_agg[m]]))
        pl_ne = np.mean([x["per_level_ne"] for x in ms], axis=0) * 100.0
        lines.append(
            f"  [{m:<18}] AllDice={np.mean([x['overall_dice'] for x in ms])*100:.2f}% | "
            f"NE-Dice={np.mean([x['ne_dice'] for x in ms])*100:.2f}% {np.round(pl_ne, 2)} | "
            f"NE-HD95={np.mean([x['ne_hd95'] for x in ms]):.3f} | NE-NSD@2={np.mean([x['ne_nsd2'] for x in ms])*100:.2f}% | "
            f"EmpFPR={np.mean([x['empty_fpr'] for x in ms])*100:.2f}% | 3D-Dice={np.mean([x['patient3d_dice'] for x in ms])*100:.2f}% | "
            f"ROI-ECE={np.mean([x['roi_ece'] for x in ms]):.4f} | ms={lat:.1f}"
        )

    # Helper to extract per-slice non-empty 20-ep-averaged vector for paired significance
    def _ne_case_vec(ep_list):
        case_folds = []
        for fi in range(len(LIDC_FOLDS)):
            chunk = ep_list[fi * N_EPISODES : (fi + 1) * N_EPISODES]
            ne_m = chunk[0][0]["ne_mask"]  # same GT across episodes
            d_stack = np.stack([x[0]["dice_mat"] for x in chunk], axis=0).mean(axis=0)  # (N_tst, R)
            case_folds.append(d_stack[ne_m])
        return np.concatenate(case_folds)

    for tag_sub, fs_dict, cons_list in [
        ("Eval 2B-1: Few-Shot Extreme Levels [A0 (most conservative), A3 (most liberal)]", fs_agg_a0a3, cons_fs_a0a3),
        ("Eval 2B-2: Few-Shot All Levels [A0, A1, A2, A3]", fs_agg_all4, cons_fs_all4),
    ]:
        lines.append(f"\n[{tag_sub}]")
        lines.append(
            f"  [0-shot Consensus  ] AllDice={np.mean([x['overall_dice'] for x in cons_list])*100:.2f}% | "
            f"NE-Dice={np.mean([x['ne_dice'] for x in cons_list])*100:.2f}% | "
            f"NE-HD95={np.mean([x['ne_hd95'] for x in cons_list]):.3f} | NE-NSD@2={np.mean([x['ne_nsd2'] for x in cons_list])*100:.2f}% | "
            f"EmpFPR={np.mean([x['empty_fpr'] for x in cons_list])*100:.2f}% | ROI-ECE={np.mean([x['roi_ece'] for x in cons_list]):.4f}"
        )
        for k in K_LIST:
            lines.append(f"  --- K = {k}-shot (mean empty support slices={np.mean(support_empty_rates[k]):.1f}%) ---")
            ph_ne_vec = _ne_case_vec(fs_dict[k]["Physics5"])
            b0_ne_vec = _ne_case_vec(fs_dict[k]["B0_Global2"])
            ft_ne_vec = _ne_case_vec(fs_dict[k]["Fcomb-Full-FT"])
            for m in fs_methods:
                ms = [x[0] for x in fs_dict[k][m]]
                lat = float(np.mean([x[1] for x in fs_dict[k][m]]))
                ne_ep = np.array([x["ne_dice"] for x in ms]).reshape(len(LIDC_FOLDS), N_EPISODES).mean(axis=0)
                all_ep = np.array([x["overall_dice"] for x in ms]).reshape(len(LIDC_FOLDS), N_EPISODES).mean(axis=0)
                lines.append(
                    f"    [{m:<18}] AllDice={all_ep.mean()*100:.2f}±{all_ep.std()*100:.2f}% | "
                    f"NE-Dice={ne_ep.mean()*100:.2f}±{ne_ep.std()*100:.2f}% | "
                    f"NE-HD95={np.mean([x['ne_hd95'] for x in ms]):.3f} | NE-NSD@2={np.mean([x['ne_nsd2'] for x in ms])*100:.2f}% | "
                    f"EmpFPR={np.mean([x['empty_fpr'] for x in ms])*100:.2f}% | 3D={np.mean([x['patient3d_dice'] for x in ms])*100:.2f}% | "
                    f"ROI-ECE={np.mean([x['roi_ece'] for x in ms]):.4f} | Adapt={lat:.1f}ms"
                )
            st_b0 = paired_stats_summary(ph_ne_vec, b0_ne_vec)
            st_ft = paired_stats_summary(ph_ne_vec, ft_ne_vec)
            lines.append(
                f"    >> NE-Dice Physics5 vs B0_Global2 : Δ={st_b0[0]*100:+.2f}% 95%CI=[{st_b0[1]*100:+.2f}%, {st_b0[2]*100:+.2f}%] | r={st_b0[4]:+.3f} | p={st_b0[3]:.2e}"
            )
            lines.append(
                f"    >> NE-Dice Physics5 vs Fcomb-FT   : Δ={st_ft[0]*100:+.2f}% 95%CI=[{st_ft[1]*100:+.2f}%, {st_ft[2]*100:+.2f}%] | r={st_ft[4]:+.3f} | p={st_ft[3]:.2e}"
            )
    return "\n".join(lines)


def main():
    t0 = time.time()
    opt = Config("configs/params_lidc.yaml")
    spliter = DatasetSpliter(opt=opt, input_size=128, val_ratio=0.15)

    disclaimer = (
        "HYBRID PHASE 2 REPORT: HONEST LIDC-IDRI CT CROSS-MODALITY & LOSS-AGNOSTIC STRESS TEST\n"
        "PROTOCOL NOTE: LIDC-IDRI masks are anonymous and area-ranked (A0 <= A1 <= A2 <= A3, following D-Persona CVPR'24).\n"
        "  This benchmark tests cross-modality CT sensitivity operating-point adaptation, empty-slice safety, patient-disjoint generalization,\n"
        "  and zero-training plug-and-play across Vanilla (no-DDC) vs DDC Stage-I backbones — NOT real clinician-ID personalization.\n"
        f"  Priors transferred ZERO-SHOT from RIGA+ Cup Fold-0 Val: la={LOCKED_LA}, lb={LOCKED_LB}, lv={LOCKED_LV} (0 CT tuning).\n"
    )

    n_workers = min(24, os.cpu_count() or 8)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        rep_van = eval_lidc_backbone(
            "Vanilla DPersona1_LIDC (No DDC Loss)",
            "../models/DPersona1_LIDC_20261201-113808/DPersona1_LIDC_{f}_best.pth",
            "../models/DPersona2_LIDC_20261211-024325/DPersona2_LIDC_{f}_best.pth",
            spliter,
            pool,
            seed=opt.RANDOM_SEED,
        )
        rep_ddc = eval_lidc_backbone(
            "DDC UGSPersona1_LIDC (DDC-Loss Stage I)",
            "../models/UGSPersona1_LIDC_M11_M20_M30_20261212-024908/UGSPersona1_LIDC_{f}_best.pth",
            None,
            spliter,
            pool,
            seed=opt.RANDOM_SEED,
        )

    elapsed = time.time() - t0
    full_rep = disclaimer + rep_van + "\n" + rep_ddc + f"\n\nPhase 2 elapsed: {elapsed:.1f}s\n"
    print(full_rep)
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(full_rep)
    print(f"Saved Phase 2 report to {OUT_REPORT}")


if __name__ == "__main__":
    main()