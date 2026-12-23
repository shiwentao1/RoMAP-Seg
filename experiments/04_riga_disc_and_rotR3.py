"""Experiment 04: RIGA+ Optic Disc (4-Fold + MESSIDOR) and Rotated-R3 holdout evaluation."""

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
    audit_tangent_basis,
    compute_dice_per_case,
    eval_fixed_support_fold,
    eval_seen_cached,
    load_net,
    make_lam_vec,
    precompute_indices_cache,
    precompute_loader_cache,
    solve_convex_map_newton,
)

import multiprocessing as mp
import os
import sys
import time
import numpy as np
import torch



from configs.config import Config
from dataloader.riga_dataset import RigaPlusSpliter
from lib.metrics_journal import paired_wilcoxon_pvalue

OUT_REPORT = os.path.join(REPORT_DIR, "04_riga_disc_and_rotR3.txt")

# Strictly locked on Fold-0 Cup Seen Val in run_gonogo_diag.py (0 test tuning!)
LOCKED_CFG = {
    "B0_Global2": (0.8, 0.2, 0.0),
    "Physics5": (0.8, 0.2, 1.5),
    "Tangent8": (0.8, 0.2, 3.0),
    "TangentPhysics11": (0.8, 0.2, 3.0),
}


@torch.no_grad()
def compute_per_rater_unseen_dice(tgt_cache, tst_cache, locked_cfg, fold_idx, opt, target_raters):
    """Lightweight helper to compute per-rater Dice breakdown on the exact same 20 episodes."""
    sup_phi = tgt_cache["phi11"].cuda()
    sup_wh = tgt_cache["w_hat"].cuda()
    sup_msks = tgt_cache["masks"][:, target_raters].cuda()
    tst_phi = tst_cache["phi11"].cuda()
    tst_gts = tst_cache["masks"][:, target_raters]

    n_sup = sup_phi.shape[0]
    n_rat = len(target_raters)
    per_r = {}

    p0 = tst_cache["p_mean"].expand(-1, n_rat, -1, -1)
    per_r["0-shot Consensus"] = compute_dice_per_case(p0, tst_gts).mean(axis=0)

    for bname in ["B0_Global2", "Physics5", "TangentPhysics11"]:
        ch_idx = BASIS_SPECS[bname]
        la, lb, lv = locked_cfg[bname]
        lam_vec = make_lam_vec(ch_idx, la, lb, lv, device="cuda")
        per_r[bname] = {}
        for k in K_LIST:
            ep_indices = []
            for ep in range(N_EPISODES):
                rng = np.random.RandomState(opt.RANDOM_SEED + ep * 101 + fold_idx)
                ep_indices.append(rng.choice(n_sup, size=k, replace=(n_sup < k)).tolist())
            ep_idx_t = torch.tensor(ep_indices, device="cuda", dtype=torch.long)
            idx_rep = ep_idx_t.repeat(n_rat, 1)
            ph_k = sup_phi[:, ch_idx][idx_rep]
            wh_k = sup_wh[idx_rep]
            y_k = torch.cat([sup_msks[:, r][ep_idx_t] for r in range(n_rat)], dim=0)
            th, _ = solve_convex_map_newton(ph_k, wh_k, y_k, lam_vec)
            th_re = th.reshape(n_rat, N_EPISODES, len(ch_idx))
            ep_rat = []
            for ep in range(N_EPISODES):
                pr = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th_re[:, ep], tst_phi[:, ch_idx])).cpu()
                ep_rat.append(compute_dice_per_case(pr, tst_gts).mean(axis=0))
            per_r[bname][k] = np.mean(ep_rat, axis=0)
    return per_r


def run_pathA_suite(title, target, protocol, folds, seen_raters, unseen_raters, s1_dir, dp_dir, locked_cfg, pool, do_audit=True):
    opt = Config("configs/params_riga.yaml")
    spliter = RigaPlusSpliter(
        opt, target=target, rater_indices=[0, 1, 2, 3, 4, 5], protocol=protocol, val_ratio=0.15
    )

    rater_names = [f"R{r + 1}" for r in unseen_raters]
    seen_names = [f"R{r + 1}" for r in seen_raters]
    lines = [
        "\n" + "=" * 88,
        f"BENCHMARK: {title}",
        f"  target={target} | protocol={protocol} | folds={folds} | Seen={seen_names} | Unseen={rater_names} | {N_EPISODES} fixed episodes",
        "=" * 88,
    ]

    seen_agg = {}
    cons_d_folds, cons_h_folds, cons_ece_folds, cons_bri_folds, cons_assd_folds = [], [], [], [], []
    method_names = ["Few-Shot Fcomb-FT"] + list(BASIS_SPECS.keys())
    unseen_agg = {
        k: {m: {"fold_ep_d": [], "fold_ep_h": [], "ece": [], "bri": [], "assd": [], "ms": [], "case_d": [], "case_h": []} for m in method_names}
        for k in K_LIST
    }
    per_rater_agg = {"0-shot Consensus": [], "B0_Global2": {k: [] for k in K_LIST}, "Physics5": {k: [] for k in K_LIST}, "TangentPhysics11": {k: [] for k in K_LIST}}

    for f in folds:
        _, _, test_loader = spliter.get_datasets(fold_idx=f)
        sub_idx = spliter.splits[f]["subtrain_index"]
        tgt_sup_idx = spliter.splits[f]["target_support_index"]

        s1_net = load_net(os.path.join(s1_dir, f"UCSPersona1_RIGA_{f}_best.pth"), "ucsp_full", True)
        dp_net = load_net(os.path.join(dp_dir, f"UCSPersona2_RIGA_{f}_best.pth"), "dpersona_proj", False)

        sub_cache = precompute_indices_cache(s1_net, spliter.dataset, sub_idx)
        tgt_cache = sub_cache if protocol == "kfold" else precompute_indices_cache(s1_net, spliter.dataset, tgt_sup_idx)
        tst_cache = precompute_loader_cache(s1_net, test_loader)

        if do_audit and f == folds[0]:
            lines.append(audit_tangent_basis(title, tst_cache))

        s_res = eval_seen_cached(
            s1_net, None, dp_net, sub_cache, tst_cache, locked_cfg, pool, "Seen",
            sup_raters=seen_raters, target_raters=seen_raters,
        )
        for m, md in s_res.items():
            seen_agg.setdefault(m, {"d": [], "h": [], "assd": [], "ece": [], "bri": [], "deach": []})
            seen_agg[m]["d"].append(md["d"])
            seen_agg[m]["h"].append(md["h"])
            seen_agg[m]["assd"].append(md["assd"])
            seen_agg[m]["ece"].append(md["ece"])
            seen_agg[m]["bri"].append(md["brier"])
            seen_agg[m]["deach"].append(md["deach"])

        if protocol == "cross_domain":
            _, cd_seen_tgt = eval_fixed_support_fold(
                s1_net, None, tgt_cache, tst_cache, locked_cfg, f, opt, pool,
                target_raters=seen_raters, k_list=[5],
            )
            lines.append(f"\n[Cross-Domain Seen {seen_names}: Source-Support vs Target-Support (K=5 MESSIDOR, 20 eps)]")
            for m, md in seen_agg.items():
                dm = np.concatenate(md["d"]).mean()
                hm = np.concatenate(md["h"]).mean()
                lines.append(
                    f"  Source-Sup | {m:<18} | Dice={dm*100:.2f}% {np.round(np.mean(md['deach'],0)*100,2)} | "
                    f"HD95={hm:.3f} | ASSD={np.mean(md['assd']):.3f} | ROI-ECE={np.mean(md['ece']):.4f} | Brier={np.mean(md['bri']):.4f}"
                )
            for m in method_names:
                lines.append(
                    f"  Target-K5  | {m:<18} | Dice={np.mean(cd_seen_tgt[5][m]['ep_dice'])*100:.2f}±{np.std(cd_seen_tgt[5][m]['ep_dice'])*100:.2f}% | "
                    f"HD95={np.mean(cd_seen_tgt[5][m]['ep_hd95']):.3f} | ROI-ECE={np.mean(cd_seen_tgt[5][m]['ep_ece']):.4f}"
                )

        c_res, u_res = eval_fixed_support_fold(
            s1_net, None, tgt_cache, tst_cache, locked_cfg, f, opt, pool, target_raters=unseen_raters
        )
        cons_d_folds.append(c_res["dice"])
        cons_h_folds.append(c_res["hd95"])
        cons_ece_folds.append(c_res["ece"])
        cons_bri_folds.append(c_res["brier"])
        cons_assd_folds.append(c_res["assd"])

        pr_fold = compute_per_rater_unseen_dice(tgt_cache, tst_cache, locked_cfg, f, opt, unseen_raters)
        per_rater_agg["0-shot Consensus"].append(pr_fold["0-shot Consensus"])
        for bname in ["B0_Global2", "Physics5", "TangentPhysics11"]:
            for k in K_LIST:
                per_rater_agg[bname][k].append(pr_fold[bname][k])

        for k in K_LIST:
            for m in method_names:
                unseen_agg[k][m]["fold_ep_d"].append(u_res[k][m]["ep_dice"])
                unseen_agg[k][m]["fold_ep_h"].append(u_res[k][m]["ep_hd95"])
                unseen_agg[k][m]["ece"].extend(u_res[k][m]["ep_ece"])
                unseen_agg[k][m]["bri"].extend(u_res[k][m]["ep_bri"])
                unseen_agg[k][m]["ms"].extend(u_res[k][m]["adapt_ms"])
                if u_res[k][m]["ep_assd"]:
                    unseen_agg[k][m]["assd"].extend(u_res[k][m]["ep_assd"])
                unseen_agg[k][m]["case_d"].append(np.mean(u_res[k][m]["case_d"], axis=0))
                unseen_agg[k][m]["case_h"].append(np.mean(u_res[k][m]["case_h"], axis=0))

        del s1_net, dp_net
        print(f"Completed eval for {title} fold {f}", flush=True)

    if protocol == "kfold":
        lines.append(f"\n[4-Fold Seen {seen_names} (Cached Subtrain Source Fit)]")
        ref_sd = np.concatenate(seen_agg["B0_Global2"]["d"])
        ref_dp = np.concatenate(seen_agg["DPersonaFair"]["d"])
        for m, md in seen_agg.items():
            cd = np.concatenate(md["d"])
            ch = np.concatenate(md["h"])
            p_b0 = paired_wilcoxon_pvalue(cd, ref_sd) if m != "B0_Global2" else 1.0
            p_dp = paired_wilcoxon_pvalue(cd, ref_dp) if m != "DPersonaFair" else 1.0
            lines.append(
                f"  [{m:<18}] Dice={cd.mean()*100:.2f}% {np.round(np.mean(md['deach'],0)*100,2)} | "
                f"HD95={ch.mean():.3f} | ASSD={np.mean(md['assd']):.3f} | ROI-ECE={np.mean(md['ece']):.4f} | Brier={np.mean(md['bri']):.4f} "
                f"| p_vs_B0={p_b0:.2e}, p_vs_DP={p_dp:.2e}"
            )

    c_d = np.concatenate(cons_d_folds)
    c_h = np.concatenate(cons_h_folds)
    c_pr = np.round(np.mean(per_rater_agg["0-shot Consensus"], axis=0) * 100.0, 2)
    lines.append(
        f"\n[Unseen {rater_names} Reference | 0-shot Consensus]: Dice={c_d.mean()*100:.2f}% {c_pr} | "
        f"HD95={c_h.mean():.3f} | ASSD={np.mean(cons_assd_folds):.3f} | ROI-ECE={np.mean(cons_ece_folds):.4f} | Brier={np.mean(cons_bri_folds):.4f}"
    )

    lines.append(f"\n--- Fixed-Support Head-to-Head on Unseen {rater_names} (20 Episodes, Case-Level Avg Wilcoxon) ---")
    for k in K_LIST:
        lines.append(f"\n=== K = {k}-shot (fixed support set across all test eyes) ===")
        ref_b0_d = np.concatenate(unseen_agg[k]["B0_Global2"]["case_d"])
        ref_ft_d = np.concatenate(unseen_agg[k]["Few-Shot Fcomb-FT"]["case_d"])
        for m in method_names:
            ep_means_d = np.mean(unseen_agg[k][m]["fold_ep_d"], axis=0)
            ep_means_h = np.mean(unseen_agg[k][m]["fold_ep_h"], axis=0)
            case_d = np.concatenate(unseen_agg[k][m]["case_d"])
            p_b0 = paired_wilcoxon_pvalue(case_d, ref_b0_d) if m != "B0_Global2" else 1.0
            p_ft = paired_wilcoxon_pvalue(case_d, ref_ft_d) if m != "Few-Shot Fcomb-FT" else 1.0
            assd_str = f" ASSD={np.mean(unseen_agg[k][m]['assd']):.3f} |" if unseen_agg[k][m]["assd"] else ""
            pr_str = ""
            if m in ["B0_Global2", "Physics5", "TangentPhysics11"]:
                pr_vals = np.round(np.mean(per_rater_agg[m][k], axis=0) * 100.0, 2)
                pr_str = f" {pr_vals}"
            lines.append(
                f"  [{m:<18}] Dice={ep_means_d.mean()*100:.2f}±{ep_means_d.std()*100:.2f}%{pr_str} | "
                f"HD95={ep_means_h.mean():.3f}±{ep_means_h.std():.3f} |{assd_str} "
                f"ROI-ECE={np.mean(unseen_agg[k][m]['ece']):.4f} | Brier={np.mean(unseen_agg[k][m]['bri']):.4f} | "
                f"Adapt={np.mean(unseen_agg[k][m]['ms']):.1f}ms | p(vs B0={p_b0:.2e}, FT={p_ft:.2e})"
            )

    return "\n".join(lines)


def main():
    t0 = time.time()
    n_workers = min(24, os.cpu_count() or 8)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        rep_disc_kf = run_pathA_suite(
            title="RIGA+ Optic Disc 4-Fold CV",
            target="disc",
            protocol="kfold",
            folds=[0, 1, 2, 3],
            seen_raters=(0, 1, 2, 3),
            unseen_raters=(4, 5),
            s1_dir="../models/RIGA_disc_S1_DDC",
            dp_dir="../models/RIGA_disc_S2_DPersonaFair",
            locked_cfg=LOCKED_CFG,
            pool=pool,
            do_audit=True,
        )
        rep_disc_cd = run_pathA_suite(
            title="RIGA+ Optic Disc Cross-Domain (MESSIDOR 440 Blind)",
            target="disc",
            protocol="cross_domain",
            folds=[0],
            seen_raters=(0, 1, 2, 3),
            unseen_raters=(4, 5),
            s1_dir="../models/RIGA_cd_disc_S1_DDC",
            dp_dir="../models/RIGA_cd_disc_S2_DPersonaFair",
            locked_cfg=LOCKED_CFG,
            pool=pool,
            do_audit=True,
        )
        rep_cup_rot = run_pathA_suite(
            title="RIGA+ Optic Cup Rotated Leave-2-Out (Hold Out Outlier R3 + R6)",
            target="cup",
            protocol="kfold",
            folds=[0, 1, 2, 3],
            seen_raters=(0, 1, 3, 4),
            unseen_raters=(2, 5),
            s1_dir="../models/RIGA_cup_rotR3_S1_DDC",
            dp_dir="../models/RIGA_cup_rotR3_S2_DPersonaFair",
            locked_cfg=LOCKED_CFG,
            pool=pool,
            do_audit=True,
        )

    elapsed = time.time() - t0
    header = (
        "PATH A UNIFIED FIXED-SUPPORT EVALUATION REPORT\n"
        f"Locked Hyperparameters (from Cup Fold-0 Seen Val, 0 test tuning): {LOCKED_CFG}\n"
    )
    full_report = header + rep_disc_kf + "\n" + rep_disc_cd + "\n" + rep_cup_rot + f"\n\nTotal eval elapsed: {elapsed:.1f}s\n"
    print(full_report)
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(full_report)
    print(f"Saved Path A report to {OUT_REPORT}")


if __name__ == "__main__":
    main()