"""Experiment 06: Forensic g_perp Fisher-curvature audit and 478-shot Oracle_R56 upper-bound comparison."""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from romap_seg.paths import REPORT_DIR, setup_runtime

setup_runtime(chdir_legacy=True)

from romap_seg.eval_core import (
    BASIS_SPECS,
    K_LIST,
    N_EPISODES,
    load_net,
    make_lam_vec,
    precompute_indices_cache,
    precompute_loader_cache,
    solve_convex_map_newton,
    solve_convex_map_seen_chunked,
)
from romap_seg.metrics import (
    compute_dice_per_case,
    compute_roi_ece_and_brier,
    compute_surface_metrics_parallel,
    compute_uncertain_ece,
)

import multiprocessing as mp
import os
import sys
import time
import numpy as np
import torch



from configs.config import Config
from dataloader.riga_dataset import RigaPlusSpliter
from lib.UCSPersona import UCSPersona

OUT_REPORT = os.path.join(REPORT_DIR, "06_gperp_audit_and_oracle.txt")
LOCKED_LA = 0.8
LOCKED_LB = 0.2
LOCKED_LV = 1.5
B0_CH = [0, 1]
PH4_CH = [0, 1, 8, 9]
PH5_CH = [0, 1, 8, 9, 10]


def load_oracle_net(ckpt_path):
    opt = Config("configs/params_riga.yaml")
    net = UCSPersona(
        input_channels=opt.INPUT_CHANNEL,
        num_classes=opt.OUTPUT_CHANNEL,
        latent_dim=6,
        no_convs_fcomb=4,
        num_experts=2,
        reg_factor=1e-5,
        original_backbone=False,
        use_ddc=False,
        arch="dpersona_proj",
        tau_0=0.12,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    missing, unexpected = net.load_state_dict(ckpt["model"], strict=False)
    bad_m = [k for k in missing if k != "seen_ab_r"]
    if bad_m or unexpected:
        raise RuntimeError(f"Unexpected mismatch in {ckpt_path}: missing={bad_m}, unexpected={unexpected}")
    net.cuda().eval()
    return net


@torch.no_grad()
def audit_gperp_suite(title, protocol, folds, s1_dir):
    opt = Config("configs/params_riga.yaml")
    spliter = RigaPlusSpliter(opt, target="cup", rater_indices=[0, 1, 2, 3, 4, 5], protocol=protocol, val_ratio=0.15)
    target_raters = (4, 5)
    lam5 = make_lam_vec(PH5_CH, LOCKED_LA, LOCKED_LB, LOCKED_LV, device="cuda")
    lam4 = make_lam_vec(PH4_CH, LOCKED_LA, LOCKED_LB, LOCKED_LV, device="cuda")

    rms_list, m2_list, hdiag_list = [], [], []
    by_k = {k: {"th5": [], "pdiff_mean": [], "pdiff_max": [], "ddice": [], "hgg_over_lv": []} for k in K_LIST}
    full_stats = {"th5": [], "pdiff_mean": [], "pdiff_max": [], "ddice": [], "hgg_over_lv": []}

    for f in folds:
        _, _, test_loader = spliter.get_datasets(fold_idx=f)
        cand_idx = spliter.splits[f]["subtrain_index"] if protocol == "kfold" else spliter.splits[f]["target_support_index"]
        s1_net = load_net(os.path.join(s1_dir, f"UCSPersona1_RIGA_{f}_best.pth"), "ucsp_full", True)
        sup_cache = precompute_indices_cache(s1_net, spliter.dataset, cand_idx)
        tst_cache = precompute_loader_cache(s1_net, test_loader)

        sup_phi5 = sup_cache["phi11"][:, PH5_CH].cuda()  # (N_sup, 5, H, W)
        sup_wh = sup_cache["w_hat"].cuda()               # (N_sup, 1, H, W)
        sup_roi = sup_cache["roi_bin"][:, 0].cuda() > 0.5
        sup_msks = sup_cache["masks"][:, target_raters].cuda()

        tst_phi5 = tst_cache["phi11"][:, PH5_CH].cuda()
        tst_gts = tst_cache["masks"][:, target_raters]
        n_sup = sup_phi5.shape[0]
        n_rat = len(target_raters)

        # 1. Channel scale & per-image Fisher diagonal at theta0=[1,0,0,0,0]
        p0 = torch.sigmoid(sup_phi5[:, 0:1])
        pq0 = (p0 * (1.0 - p0)).clamp(min=1e-6)
        roi_vals = [float(torch.sqrt((sup_phi5[:, j:j+1][sup_roi.unsqueeze(1)] ** 2).mean()).item()) for j in range(5)]
        m2_vals = [float((sup_wh[:, 0] * (sup_phi5[:, j] ** 2)).sum(dim=(-2, -1)).mean().item()) for j in range(5)]
        hd_vals = [float((sup_wh[:, 0] * pq0[:, 0] * (sup_phi5[:, j] ** 2)).sum(dim=(-2, -1)).mean().item()) for j in range(5)]
        rms_list.append(roi_vals)
        m2_list.append(m2_vals)
        hdiag_list.append(hd_vals)

        # 2. K=1,2,3,5 episodes
        for k in K_LIST:
            ep_indices = [
                np.random.RandomState(opt.RANDOM_SEED + ep * 101 + f).choice(n_sup, size=k, replace=(n_sup < k)).tolist()
                for ep in range(N_EPISODES)
            ]
            ep_idx_t = torch.tensor(ep_indices, device="cuda", dtype=torch.long)
            idx_rep = ep_idx_t.repeat(n_rat, 1)
            y_k = torch.cat([sup_msks[:, r][ep_idx_t] for r in range(n_rat)], dim=0)
            wh_k = sup_wh[idx_rep]

            th5, H5 = solve_convex_map_newton(sup_phi5[idx_rep], wh_k, y_k, lam5)
            th4, _ = solve_convex_map_newton(sup_phi5[:, :4][idx_rep], wh_k, y_k, lam4)

            h_gg_data = (H5[:, 4, 4] - LOCKED_LV).cpu().numpy()
            by_k[k]["hgg_over_lv"].append(h_gg_data / LOCKED_LV)
            by_k[k]["th5"].append(th5.cpu().numpy())

            th5_re = th5.reshape(n_rat, N_EPISODES, 5)
            th4_re = th4.reshape(n_rat, N_EPISODES, 4)
            for ep in range(N_EPISODES):
                pr5 = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th5_re[:, ep], tst_phi5)).cpu()
                pr4 = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th4_re[:, ep], tst_phi5[:, :4])).cpu()
                diff_p = torch.abs(pr5 - pr4)
                d5 = float(compute_dice_per_case(pr5, tst_gts).mean())
                d4 = float(compute_dice_per_case(pr4, tst_gts).mean())
                by_k[k]["pdiff_mean"].append(float(diff_p.mean().item()))
                by_k[k]["pdiff_max"].append(float(diff_p.max().item()))
                by_k[k]["ddice"].append((d5 - d4) * 100.0)

        # 3. Full-Support fit on candidate pool (N~478 or N=20)
        y_full = sup_msks.permute(1, 0, 2, 3).contiguous()
        th5_f = solve_convex_map_seen_chunked(sup_phi5, sup_wh, y_full, lam5)
        th4_f = solve_convex_map_seen_chunked(sup_phi5[:, :4], sup_wh, y_full, lam4)
        pr5_f = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th5_f, tst_phi5)).cpu()
        pr4_f = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th4_f, tst_phi5[:, :4])).cpu()
        diff_pf = torch.abs(pr5_f - pr4_f)
        d5_f = float(compute_dice_per_case(pr5_f, tst_gts).mean())
        d4_f = float(compute_dice_per_case(pr4_f, tst_gts).mean())
        # Hessian diagonal at theta0 across whole sup pool
        h_gg_full = float((sup_wh[:, 0] * pq0[:, 0] * (sup_phi5[:, 4] ** 2)).sum().item())
        full_stats["hgg_over_lv"].append(h_gg_full / LOCKED_LV)
        full_stats["th5"].append(th5_f.cpu().numpy())
        full_stats["pdiff_mean"].append(float(diff_pf.mean().item()))
        full_stats["pdiff_max"].append(float(diff_pf.max().item()))
        full_stats["ddice"].append((d5_f - d4_f) * 100.0)

        del s1_net

    names = ["a(l)", "b(1)", "c_u", "c_fish", "c_gperp"]
    lines = [
        "\n" + "=" * 94,
        f"PART A: g_perp FORENSIC AUDIT [{title}] (lv={LOCKED_LV})",
        "=" * 94,
        f"  ROI RMS per channel          : {dict(zip(names, np.round(np.mean(rms_list, 0), 4)))}",
        f"  Per-img E[sum w*phi^2]       : {dict(zip(names, np.round(np.mean(m2_list, 0), 4)))}",
        f"  Per-img E[H_jj] at theta0    : {dict(zip(names, np.round(np.mean(hdiag_list, 0), 4)))}",
        "",
    ]
    for k in K_LIST:
        th_arr = np.concatenate(by_k[k]["th5"], axis=0)  # (F*R*EP, 5)
        abs_mean = np.mean(np.abs(th_arr), axis=0)
        abs_max = np.max(np.abs(th_arr), axis=0)
        h_ratio = float(np.mean(by_k[k]["hgg_over_lv"]))
        lines.append(
            f"  K={k} | H_gg/lv={h_ratio:.4f} | mean(|c|)={np.round(abs_mean, 4)} (max|c_gperp|={abs_max[4]:.4f}) | "
            f"|p5-p4| mean={np.mean(by_k[k]['pdiff_mean']):.2e}, max={np.max(by_k[k]['pdiff_max']):.2e} | "
            f"Dice(Ph5-Ph4)={np.mean(by_k[k]['ddice']):+.6f}%"
        )
    th_f_arr = np.concatenate(full_stats["th5"], axis=0)
    lines.append(
        f"  Full| H_gg/lv={np.mean(full_stats['hgg_over_lv']):.2f} | mean(|c|)={np.round(np.mean(np.abs(th_f_arr), 0), 4)} "
        f"(max|c_gperp|={np.max(np.abs(th_f_arr[:,4])):.4f}) | "
        f"|p5-p4| mean={np.mean(full_stats['pdiff_mean']):.2e}, max={np.max(full_stats['pdiff_max']):.2e} | "
        f"Dice(Ph5-Ph4)={np.mean(full_stats['ddice']):+.6f}%"
    )
    return "\n".join(lines)


@torch.no_grad()
def eval_oracle_and_recovery(pool):
    opt = Config("configs/params_riga.yaml")
    spliter = RigaPlusSpliter(opt, target="cup", rater_indices=[0, 1, 2, 3, 4, 5], protocol="kfold", val_ratio=0.15)
    target_raters = (4, 5)
    folds = [0, 1, 2, 3]

    # Store full-data / oracle methods across folds
    oracle_methods = ["0-shot Consensus", "Oracle_R56 (Neural S2)", "B0_Oracle_N478", "Physics4_Oracle_N478", "Physics5_Oracle_N478"]
    ora_agg = {m: {"d": [], "deach": [], "h": [], "n1": [], "n2": [], "ece": [], "uece": [], "bri": []} for m in oracle_methods}

    # Also compute K=1,2,3,5 Dice for Physics4 and Physics5 to get exact recovery ratio on the exact same runs
    fs_dice = {m: {k: [] for k in K_LIST} for m in ["Physics4", "Physics5"]}

    for f in folds:
        _, _, test_loader = spliter.get_datasets(fold_idx=f)
        sub_idx = spliter.splits[f]["subtrain_index"]
        s1_net = load_net(f"../models/RIGA_cup_S1_DDC/UCSPersona1_RIGA_{f}_best.pth", "ucsp_full", True)
        ora_net = load_oracle_net(f"../models/RIGA_cup_S2_Oracle_R56/UCSPersona2_RIGA_{f}_best.pth")

        sub_cache = precompute_indices_cache(s1_net, spliter.dataset, sub_idx)
        tst_cache = precompute_loader_cache(s1_net, test_loader)
        tst_gts = tst_cache["masks"][:, target_raters]
        tst_roi = tst_cache["roi_bin"]
        tst_umap = tst_cache["u_map"]
        tst_phi = tst_cache["phi11"].cuda()
        tst_imgs = tst_cache["imgs"]

        sup_phi = sub_cache["phi11"].cuda()
        sup_wh = sub_cache["w_hat"].cuda()
        sup_msks = sub_cache["masks"][:, target_raters].cuda()
        y_full = sup_msks.permute(1, 0, 2, 3).contiguous()

        def _record(mname, probs):
            d_mat = compute_dice_per_case(probs, tst_gts)
            h_mat, n1_mat, n2_mat = compute_surface_metrics_parallel(probs, tst_gts, pool)
            ece, bri = compute_roi_ece_and_brier(probs, tst_gts, tst_roi)
            uece = compute_uncertain_ece(probs, tst_gts, tst_umap)
            ora_agg[mname]["d"].append(d_mat.mean(axis=1))
            ora_agg[mname]["deach"].append(d_mat.mean(axis=0))
            ora_agg[mname]["h"].append(h_mat.mean(axis=1))
            ora_agg[mname]["n1"].append(n1_mat.mean(axis=1))
            ora_agg[mname]["n2"].append(n2_mat.mean(axis=1))
            ora_agg[mname]["ece"].append(ece)
            ora_agg[mname]["uece"].append(uece)
            ora_agg[mname]["bri"].append(bri)

        # 1. 0-shot Consensus
        _record("0-shot Consensus", tst_cache["p_mean"].expand(-1, 2, -1, -1))

        # 2. Neural Oracle_R56
        ora_p = []
        for i0 in range(0, tst_imgs.shape[0], 32):
            i1 = min(i0 + 32, tst_imgs.shape[0])
            ora_p.append(torch.sigmoid(ora_net.test_step(tst_imgs[i0:i1].cuda(), sample_num=100)).cpu())
        _record("Oracle_R56 (Neural S2)", torch.cat(ora_p, dim=0))

        # 3. Full-Subtrain Convex MAP Oracles (N~478)
        for mname, ch_idx, lv_val in [
            ("B0_Oracle_N478", B0_CH, 0.0),
            ("Physics4_Oracle_N478", PH4_CH, LOCKED_LV),
            ("Physics5_Oracle_N478", PH5_CH, LOCKED_LV),
        ]:
            lam_vec = make_lam_vec(ch_idx, LOCKED_LA, LOCKED_LB, lv_val, device="cuda")
            th_r = solve_convex_map_seen_chunked(sup_phi[:, ch_idx], sup_wh, y_full, lam_vec)
            pr = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th_r, tst_phi[:, ch_idx])).cpu()
            _record(mname, pr)

        # 4. Few-shot K=1,2,3,5 Dice for Physics4 and Physics5
        n_sup = sup_phi.shape[0]
        for k in K_LIST:
            ep_indices = [
                np.random.RandomState(opt.RANDOM_SEED + ep * 101 + f).choice(n_sup, size=k, replace=(n_sup < k)).tolist()
                for ep in range(N_EPISODES)
            ]
            ep_idx_t = torch.tensor(ep_indices, device="cuda", dtype=torch.long)
            idx_rep = ep_idx_t.repeat(2, 1)
            y_k = torch.cat([sup_msks[:, r][ep_idx_t] for r in range(2)], dim=0)
            for mname, ch_idx in [("Physics4", PH4_CH), ("Physics5", PH5_CH)]:
                lam_vec = make_lam_vec(ch_idx, LOCKED_LA, LOCKED_LB, LOCKED_LV, device="cuda")
                th, _ = solve_convex_map_newton(sup_phi[:, ch_idx][idx_rep], sup_wh[idx_rep], y_k, lam_vec)
                th_re = th.reshape(2, N_EPISODES, len(ch_idx))
                ep_d = []
                for ep in range(N_EPISODES):
                    pr = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th_re[:, ep], tst_phi[:, ch_idx])).cpu()
                    ep_d.append(float(compute_dice_per_case(pr, tst_gts).mean()))
                fs_dice[mname][k].append(ep_d)

        del s1_net, ora_net
        print(f"Finished Oracle_R56 audit fold {f}", flush=True)

    lines = [
        "\n" + "=" * 94,
        "PART B: ORACLE_R56 SUPERVISED UPPER BOUND & RECOVERY RATIO [RIGA+ Cup 4-Fold Unseen R5, R6]",
        "=" * 94,
    ]
    summary_d = {}
    for m in oracle_methods:
        d = np.concatenate(ora_agg[m]["d"]).mean()
        summary_d[m] = d
        deach = np.round(np.mean(ora_agg[m]["deach"], axis=0) * 100.0, 2)
        h = np.concatenate(ora_agg[m]["h"]).mean()
        n1 = np.concatenate(ora_agg[m]["n1"]).mean()
        n2 = np.concatenate(ora_agg[m]["n2"]).mean()
        lines.append(
            f"  [{m:<23}] Dice={d*100:.2f}% {deach} | HD95={h:.3f} | NSD@1={n1*100:.2f}% | "
            f"NSD@2={n2*100:.2f}% | ROI-ECE={np.mean(ora_agg[m]['ece']):.4f} | "
            f"U-ECE={np.mean(ora_agg[m]['uece']):.4f} | Brier={np.mean(ora_agg[m]['bri']):.4f}"
        )

    d0 = summary_d["0-shot Consensus"]
    d_ora_nn = summary_d["Oracle_R56 (Neural S2)"]
    d_ora_p5 = summary_d["Physics5_Oracle_N478"]
    lines.append("\n[Few-Shot Gap Recovery vs 0-shot -> Supervised Oracles]")
    for k in K_LIST:
        for m in ["Physics4", "Physics5"]:
            dk = float(np.mean(fs_dice[m][k]))
            rec_nn = ((dk - d0) / max(d_ora_nn - d0, 1e-8)) * 100.0
            rec_p5 = ((dk - d0) / max(d_ora_p5 - d0, 1e-8)) * 100.0
            lines.append(
                f"  K={k} | {m:<8} Dice={dk*100:.2f}% | Recovery_vs_OracleR56={rec_nn:.1f}% | Recovery_vs_FullN478={rec_p5:.1f}%"
            )
    return "\n".join(lines)


def main():
    t0 = time.time()
    rep_a_kf = audit_gperp_suite("RIGA+ Cup 4-Fold CV", "kfold", [0, 1, 2, 3], "../models/RIGA_cup_S1_DDC")
    rep_a_cd = audit_gperp_suite("RIGA+ Cup MESSIDOR 440 Blind", "cross_domain", [0], "../models/RIGA_cd_cup_S1_DDC")

    n_workers = min(24, os.cpu_count() or 8)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        rep_b = eval_oracle_and_recovery(pool)

    full_rep = (
        "FORENSIC G_PERP AUDIT & ORACLE_R56 UPPER BOUND REPORT\n"
        + rep_a_kf + "\n" + rep_a_cd + "\n" + rep_b + f"\n\nElapsed: {time.time() - t0:.1f}s\n"
    )
    print(full_rep)
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(full_rep)
    print(f"Saved report to {OUT_REPORT}")


if __name__ == "__main__":
    main()