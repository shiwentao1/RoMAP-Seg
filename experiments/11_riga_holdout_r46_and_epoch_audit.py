"""Experiment 11 (Track 2): RIGA+ High-Specificity Holdout [R4, R6] + Fold-0 Epoch-Sufficiency Audit.

Part A: Seen [R1, R2, R3, R5] -> Unseen [R4, R6] (4-Fold CV), including 6x6 cross-rater swap Δ_swap(R4, R6).
Part B: Fold-0 Epoch-Sufficiency Audit on Seen [R1..R4] -> Unseen [R5, R6] (orig_80ep vs long_80/100/120ep).
"""

import copy
import multiprocessing as mp
import os
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from romap_seg.paths import REPORT_DIR, setup_runtime

setup_runtime(chdir_legacy=True)

from configs.config import Config
from dataloader.riga_dataset import RigaPlusSpliter, preprocess_riga_batch
from lib.UCSPersona import UCSPersona
from lib.initialize_optimization import GeneralizedDiceLoss
from romap_seg.eval_core import (
    K_LIST,
    N_EPISODES,
    load_net,
    precompute_loader_cache,
    run_fcomb_fewshot_ft,
)
from romap_seg.metrics import (
    compute_dice_per_case,
    compute_roi_ece_and_brier,
    compute_surface_metrics_parallel,
    compute_swap_specificity,
    compute_uncertain_ece,
    holm_bonferroni,
    paired_stats_summary,
)
from romap_seg.personalizer import RoMAPPersonalizer, safe_torch_load
from utils.utils import rand_seed

OUT_REPORT = os.path.join(REPORT_DIR, "11_riga_holdout_r46_and_epoch_audit.txt")
SAVE_DIR_R46 = "../models/RIGA_cup_holdoutR46_S1"
SAVE_DIR_EP = "../models/RIGA_cup_epoch_audit"
ORIG_F0_CKPT = "../models/RIGA_cup_S1_DDC/UCSPersona1_RIGA_0_best.pth"

SEEN_R46 = (0, 1, 2, 4)    # R1, R2, R3, R5
UNSEEN_R46 = (3, 5)        # R4, R6
SEEN_ORIG = (0, 1, 2, 3)   # R1, R2, R3, R4
UNSEEN_ORIG = (4, 5)       # R5, R6
R_NAMES = ["R1", "R2", "R3", "R4", "R5", "R6"]

LOCKED_LA = 0.8
LOCKED_LB = 0.2
LOCKED_LV = 1.5
LR = 1e-4
VAL_INTERVAL = 2


def _build_s1_riga(num_experts=4):
    return UCSPersona(
        input_channels=3,
        num_classes=1,
        latent_dim=6,
        no_convs_fcomb=4,
        num_experts=num_experts,
        reg_factor=1e-5,
        original_backbone=False,
        use_ddc=True,
        arch="ucsp_full",
        tau_0=0.12,
        beta_ged=0.5,
        beta_cal=0.5,
        lambda_u=4.0,
    ).cuda()


def train_riga_stage1(fold_idx, opt, spliter, seen_idx, save_dir, epochs=80, save_milestones=None, ckpt_prefix="UCSPersona1_RIGA"):
    os.makedirs(save_dir, exist_ok=True)
    final_ckpt = os.path.join(save_dir, f"{ckpt_prefix}_{fold_idx}_best.pth")
    if save_milestones is None and os.path.exists(final_ckpt):
        print(f"Found cached checkpoint: {final_ckpt}", flush=True)
        return final_ckpt
    if save_milestones is not None:
        m_paths = {m: os.path.join(save_dir, f"{ckpt_prefix}_{fold_idx}_best_ep{m}.pth") for m in save_milestones}
        if all(os.path.exists(p) for p in m_paths.values()):
            print(f"Found all cached epoch-audit checkpoints in {save_dir}", flush=True)
            return m_paths

    train_loader, val_loader, _ = spliter.get_datasets(fold_idx=fold_idx)
    rand_seed(opt.RANDOM_SEED + fold_idx)
    net = _build_s1_riga(num_experts=len(seen_idx))
    net.freeze_stage2_heads()
    gdl_fn = GeneralizedDiceLoss(normalization="sigmoid")
    train_args = SimpleNamespace(prior_sample_num=10, beta=0.5)
    optimizer = torch.optim.Adam(net.get_stage_parameters(stage=1), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val = -1.0
    best_state = None
    best_ep = 0
    t0 = time.time()
    m_paths = {m: os.path.join(save_dir, f"{ckpt_prefix}_{fold_idx}_best_ep{m}.pth") for m in (save_milestones or [])}

    for ep in range(epochs):
        net.train()
        ep_loss = 0.0
        n_steps = 0
        for patch, masks, _ in train_loader:
            pt, mt = preprocess_riga_batch(patch, masks, training=True)
            x = pt.cuda(non_blocking=True)
            y = mt[:, list(seen_idx)].cuda(non_blocking=True)
            optimizer.zero_grad()
            loss, _, _ = net.train_step(train_args, x, y, gdl_fn, stage=1)
            if torch.isnan(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            optimizer.step()
            ep_loss += float(loss.detach().item())
            n_steps += 1
        scheduler.step()

        if (ep + 1) % VAL_INTERVAL == 0 or (ep + 1) == epochs:
            net.eval()
            vd = []
            with torch.no_grad():
                for patch, masks, _ in val_loader:
                    pt, mt = preprocess_riga_batch(patch, masks, training=False)
                    _, _, _, pm, _ = net.extract_stage1_rulers(pt.cuda())
                    d = compute_dice_per_case(pm.cpu().expand(-1, len(seen_idx), -1, -1), mt[:, list(seen_idx)]).mean()
                    vd.append(float(d))
            vm = float(np.mean(vd))
            if vm > best_val:
                best_val = vm
                best_ep = ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                if save_milestones is None:
                    torch.save({"epoch": best_ep, "best_val_dice": best_val, "seen_raters": seen_idx, "model": best_state}, final_ckpt)
            if (ep + 1) % 20 == 0 or (ep + 1) == epochs:
                print(
                    f"  [RIGA S1 {ckpt_prefix} F{fold_idx} Ep {ep+1:03d}/{epochs}] "
                    f"Loss={ep_loss/max(n_steps,1):.4f} | ValDice={vm*100:.2f}% (Best={best_val*100:.2f}% @ep{best_ep}) | {time.time()-t0:.0f}s",
                    flush=True,
                )

        if save_milestones and (ep + 1) in m_paths:
            torch.save({"epoch": best_ep, "milestone": ep + 1, "best_val_dice": best_val, "seen_raters": seen_idx, "model": best_state}, m_paths[ep + 1])

    del net
    torch.cuda.empty_cache()
    return m_paths if save_milestones is not None else final_ckpt


def _dice_row_gpu(prob_1, gts_6):
    pb = (prob_1 > 0.5).float()
    gb = (gts_6 > 0.5).float()
    inter = (pb * gb).sum(dim=(-2, -1))
    denom = pb.sum(dim=(-2, -1)) + gb.sum(dim=(-2, -1))
    d = torch.where(denom > 0, (2.0 * inter) / denom.clamp(min=1e-8), torch.ones_like(denom))
    return d.mean(dim=0).cpu().numpy().astype(np.float64)


def run_partA_holdout_r46(opt, pool):
    t0 = time.time()
    spliter = RigaPlusSpliter(opt, target="cup", rater_indices=[0, 1, 2, 3, 4, 5], protocol="kfold", val_ratio=0.15)
    pers_unif = RoMAPPersonalizer(mode="platt_uniform", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV)
    pers_b0 = RoMAPPersonalizer(mode="b0_roi", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV)
    pers_ph4 = RoMAPPersonalizer(mode="physics4", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV)

    methods = ["Uniform-Platt", "B0_ROI", "RoMAP-2D", "Fcomb-Full-FT"]
    agg = {
        k: {m: {"ep_d": [], "ep_h": [], "ep_n2": [], "ece": [], "uece": [], "bri": [], "ms": [], "case_d": [], "r4_d": [], "r6_d": []} for m in methods}
        for k in K_LIST
    }
    z0_u_d, z0_u_each, z0_u_h, z0_u_n2, z0_u_ece, z0_u_uece = [], [], [], [], [], []
    swap_k5 = {m: [] for m in ["RoMAP-2D", "Fcomb-Full-FT"]}
    swap_full = {m: [] for m in ["RoMAP-2D", "Fcomb-Full-FT"]}

    for f in range(4):
        ckpt_path = train_riga_stage1(f, opt, spliter, SEEN_R46, SAVE_DIR_R46, epochs=80, ckpt_prefix="UCSPersona1_RIGA")
        s1_net = _build_s1_riga(num_experts=4)
        missing, unexpected = s1_net.load_state_dict(safe_torch_load(ckpt_path, map_location="cpu")["model"], strict=False)
        bad_m = [k for k in missing if k != "seen_ab_r"]
        if bad_m or unexpected:
            raise RuntimeError(f"Unexpected state_dict mismatch in {ckpt_path}: missing={bad_m}, unexpected={unexpected}")
        s1_net.eval()

        _, _, test_loader = spliter.get_datasets(fold_idx=f)
        sub_idx = spliter.splits[f]["subtrain_index"]
        sub_loader = DataLoader(Subset(spliter.dataset, sub_idx), batch_size=32, shuffle=False)
        sub_cache = precompute_loader_cache(s1_net, sub_loader)
        tst_cache = precompute_loader_cache(s1_net, test_loader)
        fcomb_tmpl = copy.deepcopy(s1_net.fcomb).cpu()
        del s1_net

        sup_b4 = pers_ph4.build_bases(sub_cache["imgs"].cuda(), sub_cache["p_mean"].cuda(), sub_cache["u_map"].cuda())
        sup_bu = pers_unif.build_bases(sub_cache["imgs"].cuda(), sub_cache["p_mean"].cuda(), sub_cache["u_map"].cuda())
        tst_b4 = pers_ph4.build_bases(tst_cache["imgs"].cuda(), tst_cache["p_mean"].cuda(), tst_cache["u_map"].cuda())

        tst_gts_u = tst_cache["masks"][:, list(UNSEEN_R46)]
        tst_roi = tst_b4["roi_bin"].cpu()
        tst_umap = tst_cache["u_map"]
        p0_u = tst_cache["p_mean"].expand(-1, 2, -1, -1)
        d0 = compute_dice_per_case(p0_u, tst_gts_u)
        h0, _, n2_0 = compute_surface_metrics_parallel(p0_u, tst_gts_u, pool)
        e0, _ = compute_roi_ece_and_brier(p0_u, tst_gts_u, tst_roi)
        ue0 = compute_uncertain_ece(p0_u, tst_gts_u, tst_umap)
        z0_u_d.append(d0.mean(axis=1)); z0_u_each.append(d0.mean(axis=0))
        z0_u_h.append(h0.mean(axis=1)); z0_u_n2.append(n2_0.mean(axis=1))
        z0_u_ece.append(e0); z0_u_uece.append(ue0)

        sup_phi4 = sup_b4["phi"]; sup_wh = sup_b4["w_hat"]; sup_wu = sup_bu["w_hat"]
        sup_y_all = sub_cache["masks"].cuda()
        sup_y_u = sup_y_all[:, list(UNSEEN_R46)]
        tst_y_all = tst_cache["masks"].cuda()
        sf_c = sub_cache["feats"].cuda(); smu_c = sub_cache["mu"].cuda()
        qf_c = tst_cache["feats"].cuda(); qmu_c = tst_cache["mu"].cuda()
        n_sup = sup_phi4.shape[0]

        def _rec(k_val, mname, pr_u, ms_val):
            dm = compute_dice_per_case(pr_u, tst_gts_u)
            ch, _, cn2 = compute_surface_metrics_parallel(pr_u, tst_gts_u, pool)
            ece, bri = compute_roi_ece_and_brier(pr_u, tst_gts_u, tst_roi)
            uece = compute_uncertain_ece(pr_u, tst_gts_u, tst_umap)
            s = agg[k_val][mname]
            s["ep_d"].append(float(dm.mean())); s["ep_h"].append(float(ch.mean())); s["ep_n2"].append(float(cn2.mean()))
            s["ece"].append(ece); s["uece"].append(uece); s["bri"].append(bri); s["ms"].append(ms_val)
            s["case_d"].append(dm.mean(axis=1)); s["r4_d"].append(float(dm[:, 0].mean())); s["r6_d"].append(float(dm[:, 1].mean()))

        for k in K_LIST:
            ep_idx = [np.random.RandomState(opt.RANDOM_SEED + ep * 101 + f).choice(n_sup, size=k, replace=False).tolist() for ep in range(N_EPISODES)]
            ep_t = torch.tensor(ep_idx, device="cuda", dtype=torch.long)
            idx_rep = ep_t.repeat(2, 1)
            y_k = torch.cat([sup_y_u[:, r][ep_t] for r in range(2)], dim=0)

            for mname, pobj, psrc, wsrc in [
                ("Uniform-Platt", pers_unif, sup_phi4[:, :2], sup_wu),
                ("B0_ROI", pers_b0, sup_phi4[:, :2], sup_wh),
                ("RoMAP-2D", pers_ph4, sup_phi4, sup_wh),
            ]:
                torch.cuda.synchronize(); t_s = time.perf_counter()
                with torch.no_grad():
                    th, _ = pobj.solve_newton_batched(psrc[idx_rep], wsrc[idx_rep], y_k)
                torch.cuda.synchronize()
                ms_r = ((time.perf_counter() - t_s) * 1000.0) / (N_EPISODES * 2)
                th_re = th.reshape(2, N_EPISODES, psrc.shape[1])
                tst_p = tst_b4["phi"][:, : psrc.shape[1]]
                for ep in range(N_EPISODES):
                    with torch.no_grad():
                        pr = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th_re[:, ep], tst_p)).cpu()
                    _rec(k, mname, pr, ms_r)

            for ep, ci in enumerate(ep_idx):
                pr_l, ms_l = [], []
                for r in range(2):
                    p, m = run_fcomb_fewshot_ft(fcomb_tmpl, sf_c[ci], smu_c[ci], sup_wh[ci], sup_y_u[ci, r], qf_c, qmu_c, steps=25, lr=2e-3, l2_w=0.02)
                    pr_l.append(p); ms_l.append(m)
                _rec(k, "Fcomb-Full-FT", torch.cat(pr_l, dim=1), float(np.mean(ms_l)))

        # 6x6 cross-rater swap matrix at K=5 and Full (N=478)
        ep5 = [np.random.RandomState(opt.RANDOM_SEED + ep * 101 + f).choice(n_sup, size=5, replace=False).tolist() for ep in range(N_EPISODES)]
        ep5_t = torch.tensor(ep5, device="cuda", dtype=torch.long)
        with torch.no_grad():
            th6, _ = pers_ph4.solve_newton_batched(sup_phi4[ep5_t.repeat(6, 1)], sup_wh[ep5_t.repeat(6, 1)], torch.cat([sup_y_all[:, r][ep5_t] for r in range(6)], dim=0))
            th6 = th6.reshape(6, N_EPISODES, 4)
        for ep in range(N_EPISODES):
            mat_p = np.zeros((6, 6))
            mat_f = np.zeros((6, 6))
            ci = ep5[ep]
            for a in range(6):
                with torch.no_grad():
                    pr_p = torch.sigmoid(torch.einsum("d,ndhw->nhw", th6[a, ep], tst_b4["phi"])).unsqueeze(1)
                mat_p[a] = _dice_row_gpu(pr_p, tst_y_all)
                pr_f, _ = run_fcomb_fewshot_ft(fcomb_tmpl, sf_c[ci], smu_c[ci], sup_wh[ci], sup_y_all[ci, a], qf_c, qmu_c, steps=25, lr=2e-3, l2_w=0.02)
                mat_f[a] = _dice_row_gpu(pr_f.cuda(), tst_y_all)
            swap_k5["RoMAP-2D"].append(mat_p)
            swap_k5["Fcomb-Full-FT"].append(mat_f)

        with torch.no_grad():
            th6_full = pers_ph4.solve_chunked(sup_phi4, sup_wh, sup_y_all.permute(1, 0, 2, 3).contiguous())
            mat_pf = np.zeros((6, 6))
            for a in range(6):
                pr_p = torch.sigmoid(torch.einsum("d,ndhw->nhw", th6_full[a], tst_b4["phi"])).unsqueeze(1)
                mat_pf[a] = _dice_row_gpu(pr_p, tst_y_all)
        swap_full["RoMAP-2D"].append(mat_pf)
        del sub_cache, tst_cache, fcomb_tmpl
        torch.cuda.empty_cache()
        print(f"Finished Holdout [R4,R6] fold {f} ({time.time()-t0:.0f}s)", flush=True)

    def _fep(vals):
        return np.array(vals, dtype=np.float64).reshape(4, N_EPISODES).mean(axis=0)

    def _fcase(lst):
        return np.concatenate([np.mean(lst[fi * N_EPISODES : (fi + 1) * N_EPISODES], axis=0) for fi in range(4)])

    lines = [
        "=" * 108,
        "PART A: RIGA+ CUP HIGH-SPECIFICITY HOLDOUT [Seen R1,R2,R3,R5 -> Unseen R4(large), R6(small)] (4-Fold CV)",
        "=" * 108,
        f"[0-shot Unseen R4,R6]: Dice={np.concatenate(z0_u_d).mean()*100:.2f}% {np.round(np.mean(z0_u_each,0)*100,2)} | "
        f"HD95={np.concatenate(z0_u_h).mean():.3f} | NSD@2={np.concatenate(z0_u_n2).mean()*100:.2f}% | "
        f"ROI-ECE={np.mean(z0_u_ece):.4f} | U-ECE={np.mean(z0_u_uece):.4f}",
    ]
    comp = ["Uniform-Platt", "B0_ROI", "Fcomb-Full-FT"]
    raw_p = {t: [paired_stats_summary(_fcase(agg[k]["RoMAP-2D"]["case_d"]), _fcase(agg[k][t]["case_d"]))[3] for k in K_LIST] for t in comp}
    holm_p = {t: holm_bonferroni(raw_p[t]) for t in comp}
    for ik, k in enumerate(K_LIST):
        lines.append(f"\n--- K = {k}-shot ---")
        for m in methods:
            s = agg[k][m]
            ep_d = _fep(s["ep_d"]); ep_h = _fep(s["ep_h"]); ep_n2 = _fep(s["ep_n2"])
            lines.append(
                f"  [{m:<14}] Dice={ep_d.mean()*100:.2f}±{ep_d.std()*100:.2f}% [R4={np.mean(s['r4_d'])*100:.2f} R6={np.mean(s['r6_d'])*100:.2f}] | "
                f"HD95={ep_h.mean():.3f} | NSD@2={ep_n2.mean()*100:.2f}% | ROI-ECE={np.mean(s['ece']):.4f} | U-ECE={np.mean(s['uece']):.4f} | Adapt={np.mean(s['ms']):.1f}ms"
            )
        for t in comp:
            st = paired_stats_summary(_fcase(agg[k]["RoMAP-2D"]["case_d"]), _fcase(agg[k][t]["case_d"]))
            lines.append(f"  >> RoMAP-2D vs {t:<13}: Δ={st[0]*100:+.2f}% 95%CI=[{st[1]*100:+.2f}%, {st[2]*100:+.2f}%] | r={st[4]:+.3f} | p_holm={holm_p[t][ik]:.2e}")

    for label, mat in [
        ("RoMAP-2D | K=5 6x6 Swap", np.mean(swap_k5["RoMAP-2D"], axis=0)),
        ("Fcomb-Full-FT | K=5 6x6 Swap", np.mean(swap_k5["Fcomb-Full-FT"], axis=0)),
        ("RoMAP-2D | Full(N=478) 6x6 Swap", np.mean(swap_full["RoMAP-2D"], axis=0)),
    ]:
        lines.append(f"\n[{label}]")
        lines.append("          " + "  ".join(f"{r:>5}" for r in R_NAMES))
        for a in range(6):
            lines.append(f"  th_{R_NAMES[a]}   " + " ".join(f"{mat[a, b]*100:6.2f}" for b in range(6)))
        sw46 = compute_swap_specificity(mat, 3, 5)
        diag = np.diag(mat); offd = (mat.sum() - diag.sum()) / 30.0
        lines.append(f"  >> Δ_swap(R4,R6)={sw46:+.3f}% | mean_diag-offdiag_all6={(diag.mean()-offd)*100:+.3f}%")
    return "\n".join(lines)


def run_partB_epoch_audit(opt, pool):
    spliter = RigaPlusSpliter(opt, target="cup", rater_indices=[0, 1, 2, 3, 4, 5], protocol="kfold", val_ratio=0.15)
    m_paths = train_riga_stage1(0, opt, spliter, SEEN_ORIG, SAVE_DIR_EP, epochs=120, save_milestones=[80, 100, 120], ckpt_prefix="Audit1_RIGA")
    ckpts = [
        ("orig_80ep", ORIG_F0_CKPT),
        ("long_80ep", m_paths[80]),
        ("long_100ep", m_paths[100]),
        ("long_120ep", m_paths[120]),
    ]
    pers_ph4 = RoMAPPersonalizer(mode="physics4", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV)
    _, _, test_loader = spliter.get_datasets(fold_idx=0)
    sub_idx = spliter.splits[0]["subtrain_index"]
    sub_loader = DataLoader(Subset(spliter.dataset, sub_idx), batch_size=32, shuffle=False)

    lines = [
        "\n" + "=" * 108,
        "PART B: FOLD-0 EPOCH-SUFFICIENCY AUDIT (RIGA+ Cup, Seen [R1..R4] -> Unseen [R5, R6], 80 vs 100 vs 120 epochs)",
        "=" * 108,
    ]
    for tag, cp in ckpts:
        ck = safe_torch_load(cp, map_location="cpu")
        s1_net = _build_s1_riga(num_experts=4)
        missing, unexpected = s1_net.load_state_dict(ck["model"], strict=False)
        bad_m = [k for k in missing if k != "seen_ab_r"]
        if bad_m or unexpected:
            raise RuntimeError(f"Unexpected state_dict mismatch in {cp}: missing={bad_m}, unexpected={unexpected}")
        s1_net.eval()
        sc = precompute_loader_cache(s1_net, sub_loader)
        tc = precompute_loader_cache(s1_net, test_loader)
        fcomb_tmpl = copy.deepcopy(s1_net.fcomb).cpu()
        del s1_net

        sb = pers_ph4.build_bases(sc["imgs"].cuda(), sc["p_mean"].cuda(), sc["u_map"].cuda())
        tb = pers_ph4.build_bases(tc["imgs"].cuda(), tc["p_mean"].cuda(), tc["u_map"].cuda())
        gt_s = tc["masks"][:, :4]; gt_u = tc["masks"][:, (4, 5)]
        d0_s = compute_dice_per_case(tc["p_mean"].expand(-1, 4, -1, -1), gt_s).mean()
        d0_u = compute_dice_per_case(tc["p_mean"].expand(-1, 2, -1, -1), gt_u).mean()
        lines.append(
            f"\n[{tag:<10} | best_ep={ck.get('epoch','?')} valDice={ck.get('best_val_dice', ck.get('best_score', 0))*100:.2f}%] "
            f"0-shot Seen={d0_s*100:.2f}% | Unseen={d0_u*100:.2f}% | p_min={float(tc['p_mean'].min()):.6f} roi={float(tb['roi_bin'].mean()):.4f}"
        )
        sup_y_u = sc["masks"][:, (4, 5)].cuda()
        sf_c = sc["feats"].cuda(); smu_c = sc["mu"].cuda(); qf_c = tc["feats"].cuda(); qmu_c = tc["mu"].cuda()
        n_sup = sb["phi"].shape[0]
        for k in (1, 5):
            ep_idx = [np.random.RandomState(opt.RANDOM_SEED + ep * 101).choice(n_sup, size=k, replace=False).tolist() for ep in range(N_EPISODES)]
            ep_t = torch.tensor(ep_idx, device="cuda", dtype=torch.long)
            with torch.no_grad():
                th, _ = pers_ph4.solve_newton_batched(sb["phi"][ep_t.repeat(2, 1)], sb["w_hat"][ep_t.repeat(2, 1)], torch.cat([sup_y_u[:, r][ep_t] for r in range(2)], dim=0))
                th = th.reshape(2, N_EPISODES, 4)
            ph_ds, ft_ds = [], []
            for ep, ci in enumerate(ep_idx):
                with torch.no_grad():
                    pr_p = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th[:, ep], tb["phi"])).cpu()
                ph_ds.append(compute_dice_per_case(pr_p, gt_u).mean())
                pr_l = [run_fcomb_fewshot_ft(fcomb_tmpl, sf_c[ci], smu_c[ci], sb["w_hat"][ci], sup_y_u[ci, r], qf_c, qmu_c, steps=25, lr=2e-3, l2_w=0.02)[0] for r in range(2)]
                ft_ds.append(compute_dice_per_case(torch.cat(pr_l, dim=1), gt_u).mean())
            lines.append(f"  K={k}: RoMAP-2D={np.mean(ph_ds)*100:.2f}±{np.std(ph_ds)*100:.2f}% | Fcomb-FT={np.mean(ft_ds)*100:.2f}±{np.std(ft_ds)*100:.2f}%")
        del sc, tc, fcomb_tmpl
        torch.cuda.empty_cache()
    return "\n".join(lines)


def main():
    t_all = time.time()
    opt = Config("configs/params_riga.yaml")
    n_workers = min(16, os.cpu_count() or 8)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        rep_a = run_partA_holdout_r46(opt, pool)
        rep_b = run_partB_epoch_audit(opt, pool)
    rep = rep_a + "\n" + rep_b + f"\n\nElapsed: {time.time() - t_all:.1f}s\n"
    print(rep)
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(rep)
    print(f"Saved report to {OUT_REPORT}")


if __name__ == "__main__":
    main()
