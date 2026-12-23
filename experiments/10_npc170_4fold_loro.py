"""Experiment 10 (Track 1): NPC-170 4-Fold Patient x LORO Joint CV (120 unique 3D patients).

Each fold holds out 30 blind test patients AND rotates 1 unseen real doctor (a4, a3, a2, a1).
Support scans for K=1,2,3,5 whole 3D patients come strictly from 15 out-of-sample val/support
patients (zero Stage-I memorization bias, zero pairwise patient overlap).
Uses 3D volume-level ROI normalization (`volume_level=True`) and zero-shot locked RIGA+ priors.
"""

import copy
import multiprocessing as mp
import os
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, distance_transform_edt
from torch.utils.data import DataLoader

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from romap_seg.paths import REPORT_DIR, setup_runtime

setup_runtime(chdir_legacy=True)

from lib.UCSPersona import UCSPersona
from lib.initialize_optimization import GeneralizedDiceLoss
from romap_seg.metrics import (
    bayes_expected_dice_thresh,
    compute_roi_ece_and_brier,
    compute_swap_specificity,
    compute_uncertain_ece,
    holm_bonferroni,
    paired_stats_summary,
)
from romap_seg.npc170_dataset import NPC170SliceTrainDataset, get_npc170_4fold_splits
from romap_seg.personalizer import RoMAPPersonalizer, compute_3d_z_context, safe_torch_load
from utils.utils import rand_seed

OUT_REPORT = os.path.join(REPORT_DIR, "10_npc170_4fold_loro.txt")
SAVE_DIR = "../models/NPC170_4Fold_LORO_S1"

SEED = 1337
UNSEEN_BY_FOLD = [3, 2, 1, 0]  # Fold 0->a4, 1->a3, 2->a2, 3->a1
EPOCHS = 80
LR = 1e-4
BATCH_SIZE = 12
VAL_INTERVAL = 2
IMG_SIZE = 128

K_LIST_PAT = [1, 2, 3, 5]
N_EPISODES = 20
LOCKED_LA = 0.8
LOCKED_LB = 0.2
LOCKED_LV = 1.5
R_NAMES = ["a1", "a2", "a3", "a4"]


def _build_stage1_model():
    return UCSPersona(
        input_channels=3,
        num_classes=1,
        latent_dim=6,
        no_convs_fcomb=4,
        num_experts=3,
        reg_factor=1e-5,
        original_backbone=False,
        use_ddc=True,
        arch="ucsp_full",
        tau_0=0.12,
        beta_ged=0.5,
        beta_cal=0.5,
        lambda_u=4.0,
    ).cuda()


def compute_3d_dice(pred_vol, gt_vol, thresh=0.5):
    pb = pred_vol > thresh
    gb = gt_vol > 0.5
    inter = float(np.logical_and(pb, gb).sum())
    denom = float(pb.sum() + gb.sum())
    return (2.0 * inter / denom) if denom > 0.0 else 1.0


def _surface_3d_worker(args):
    pb, gb, spacing, tol_mm = args
    p_any = bool(pb.any())
    g_any = bool(gb.any())
    if not p_any and not g_any:
        return 0.0, 1.0
    if not p_any or not g_any:
        return 60.0, 0.0
    p_s = pb & (~binary_erosion(pb))
    g_s = gb & (~binary_erosion(gb))
    dt_p = distance_transform_edt(~p_s, sampling=spacing)
    dt_g = distance_transform_edt(~g_s, sampling=spacing)
    d_pg = dt_g[p_s]
    d_gp = dt_p[g_s]
    all_d = np.concatenate([d_pg, d_gp])
    return float(np.percentile(all_d, 95)), float(0.5 * ((d_pg <= tol_mm).mean() + (d_gp <= tol_mm).mean()))


def compute_empty_slice_stats(pred_vol, gt_vol, thresh=0.5):
    pb = pred_vol > thresh
    gb = gt_vol > 0.5
    g_sums = gb.reshape(gb.shape[0], -1).sum(axis=1)
    p_sums = pb.reshape(pb.shape[0], -1).sum(axis=1)
    emp = g_sums == 0
    n_emp = int(emp.sum())
    if n_emp == 0:
        return 0, 0, 0.0
    fp_px = p_sums[emp]
    return n_emp, int((fp_px > 0).sum()), float(fp_px.sum())


def eval_volumes_metrics(pred_list, gt_list, spacings, pool, thresh_list=None, tol_mm=2.0):
    if thresh_list is None:
        thresh_list = [0.5] * len(pred_list)
    dices = np.array([compute_3d_dice(p, g, t) for p, g, t in zip(pred_list, gt_list, thresh_list)], dtype=np.float64)
    tasks = [((p > t), (g > 0.5), sp, tol_mm) for p, g, t, sp in zip(pred_list, gt_list, thresh_list, spacings)]
    surf = pool.map(_surface_3d_worker, tasks)
    hd95s = np.array([x[0] for x in surf], dtype=np.float64)
    nsds = np.array([x[1] for x in surf], dtype=np.float64)
    tot_emp, tot_fp_sl, tot_fp_px = 0, 0, 0.0
    for p, g, t in zip(pred_list, gt_list, thresh_list):
        ne, nfp, px = compute_empty_slice_stats(p, g, t)
        tot_emp += ne
        tot_fp_sl += nfp
        tot_fp_px += px
    emp_fpr = (100.0 * tot_fp_sl / tot_emp) if tot_emp > 0 else 0.0
    fp_px_per_emp = (tot_fp_px / tot_emp) if tot_emp > 0 else 0.0
    return dices, hd95s, nsds, emp_fpr, fp_px_per_emp


def eval_calibration_all_slices(pred_list, gt_list, roi_list, umap_list):
    pr = torch.from_numpy(np.concatenate(pred_list, axis=0)).unsqueeze(1).float()
    gt = torch.from_numpy(np.concatenate(gt_list, axis=0)).unsqueeze(1).float()
    roi = torch.cat(roi_list, dim=0).cpu().float()
    um = torch.cat(umap_list, dim=0).cpu().float()
    ece, bri = compute_roi_ece_and_brier(pr, gt, roi)
    uece = compute_uncertain_ece(pr, gt, um)
    return ece, uece, bri


@torch.no_grad()
def precompute_vol_cache(net, volumes, batch_size=32):
    caches = []
    for v in volumes:
        imgs = v["imgs"]
        D = imgs.shape[0]
        pm_l, um_l, ft_l, mu_l = [], [], [], []
        for i0 in range(0, D, batch_size):
            i1 = min(i0 + batch_size, D)
            feats, mu, _, p_mean, u_map = net.extract_stage1_rulers(imgs[i0:i1].cuda())
            pm_l.append(p_mean.cpu())
            um_l.append(u_map.cpu())
            ft_l.append(feats.cpu().half())
            mu_l.append(mu.cpu())
        pm = torch.cat(pm_l, dim=0)
        um = torch.cat(um_l, dim=0)
        caches.append(
            {
                "pid": v["pid"],
                "imgs": imgs,
                "masks": v["masks"],
                "spacing": v["spacing"],
                "p_mean": pm,
                "u_map": um,
                "z_ctx": compute_3d_z_context(pm),
                "feats": torch.cat(ft_l, dim=0),
                "mu": torch.cat(mu_l, dim=0),
            }
        )
    return caches


def train_stage1_fold(fold_idx, trn_vols, val_vols, seen_raters):
    os.makedirs(SAVE_DIR, exist_ok=True)
    ckpt_path = os.path.join(SAVE_DIR, f"UCSPersona1_NPC_f{fold_idx}_best.pth")
    if os.path.exists(ckpt_path):
        print(f"Found cached Stage-I checkpoint for fold {fold_idx}: {ckpt_path}", flush=True)
        return ckpt_path

    rand_seed(SEED + fold_idx)
    train_ds = NPC170SliceTrainDataset(trn_vols, seen_raters=seen_raters, augment=True)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    print(f"=== Fold {fold_idx} | Seen={[R_NAMES[r] for r in seen_raters]} | {len(trn_vols)} pts ({len(train_ds)} slices) ===", flush=True)

    net = _build_stage1_model()
    net.freeze_stage2_heads()
    gdl_fn = GeneralizedDiceLoss(normalization="sigmoid")
    train_args = SimpleNamespace(prior_sample_num=10, beta=0.5)
    optimizer = torch.optim.Adam(net.get_stage_parameters(stage=1), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_val = -1.0
    t0 = time.time()
    for ep in range(EPOCHS):
        net.train()
        ep_loss = 0.0
        n_steps = 0
        for imgs, msks, _ in train_loader:
            x = imgs.cuda(non_blocking=True)
            y = msks.cuda(non_blocking=True)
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

        if (ep + 1) % VAL_INTERVAL == 0 or (ep + 1) == EPOCHS:
            net.eval()
            val_dices = []
            with torch.no_grad():
                for v in val_vols:
                    p_l = []
                    for i0 in range(0, v["imgs"].shape[0], 32):
                        i1 = min(i0 + 32, v["imgs"].shape[0])
                        _, _, _, pm, _ = net.extract_stage1_rulers(v["imgs"][i0:i1].cuda())
                        p_l.append(pm.cpu())
                    pm_v = torch.cat(p_l, dim=0)[:, 0].numpy()
                    val_dices.append(float(np.mean([compute_3d_dice(pm_v, v["masks"][:, r].numpy()) for r in seen_raters])))
            vm = float(np.mean(val_dices))
            if vm > best_val:
                best_val = vm
                torch.save(
                    {"epoch": ep + 1, "best_val_3d_dice": best_val, "seen_raters": seen_raters, "model": net.state_dict()},
                    ckpt_path,
                )
            if (ep + 1) in (20, 40, 60, EPOCHS):
                print(
                    f"  [NPC-LORO F{fold_idx} Ep {ep+1:02d}/{EPOCHS}] Loss={ep_loss/max(n_steps,1):.4f} | "
                    f"Val3DDice={vm*100:.2f}% (Best={best_val*100:.2f}%) | {time.time()-t0:.0f}s",
                    flush=True,
                )
    del net
    torch.cuda.empty_cache()
    return ckpt_path


def build_basis_bank_volnorm(pers, caches):
    bank = []
    for c in caches:
        with torch.no_grad():
            b = pers.build_bases(
                c["imgs"].cuda(), c["p_mean"].cuda(), c["u_map"].cuda(), z_ctx=c["z_ctx"].cuda(), volume_level=True
            )
        bank.append({"phi": b["phi"].cpu(), "w_hat": b["w_hat"].cpu(), "roi_bin": b["roi_bin"].cpu()})
    return bank


def fit_and_predict_romap(pers, sup_bank, sup_caches, pat_indices, rater_idx, qry_bank):
    phi_s = torch.cat([sup_bank[i]["phi"] for i in pat_indices], dim=0).cuda()
    w_s = torch.cat([sup_bank[i]["w_hat"] for i in pat_indices], dim=0).cuda()
    y_s = torch.cat([sup_caches[i]["masks"][:, rater_idx] for i in pat_indices], dim=0).unsqueeze(0).cuda()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        th = pers.solve_chunked(phi_s, w_s, y_s, max_iters=12, chunk_size=64)[0]
    torch.cuda.synchronize()
    adapt_ms = (time.perf_counter() - t0) * 1000.0

    preds = []
    with torch.no_grad():
        for qb in qry_bank:
            pr = torch.sigmoid(torch.einsum("d,ndhw->nhw", th, qb["phi"].cuda())).cpu().numpy()
            preds.append(pr)
    return preds, th.cpu().numpy(), adapt_ms


def run_fcomb_ft_patients(fcomb_template, sup_caches, sup_w_list, rater_idx, qry_caches, steps=25, lr=2e-3, l2_w=0.02, bs=48, seed=1337):
    sup_f = torch.cat([c["feats"] for c in sup_caches], dim=0)
    sup_mu = torch.cat([c["mu"] for c in sup_caches], dim=0)
    sup_w = torch.cat(sup_w_list, dim=0)
    sup_y = torch.cat([c["masks"][:, rater_idx] for c in sup_caches], dim=0)
    N, _, H, W = sup_f.shape

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fcomb = copy.deepcopy(fcomb_template).cuda()
    fcomb.train()
    orig = [p.detach().clone() for p in fcomb.parameters()]
    params = list(fcomb.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.RandomState(seed)

    for _ in range(steps):
        bi = np.arange(N) if N <= bs else rng.choice(N, size=bs, replace=False)
        sf = sup_f[bi].cuda().float()
        smu = sup_mu[bi].cuda().float()
        wf = sup_w[bi, 0].cuda().float()
        sy = sup_y[bi].cuda().float()
        z_sup = smu.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
        inp = torch.cat([sf, z_sup], dim=1)
        opt.zero_grad()
        logits = fcomb.last_layer(fcomb.layers(inp)).squeeze(1)
        bce = (wf * (F.softplus(logits) - sy * logits)).sum(dim=(-2, -1)).mean()
        probs = torch.sigmoid(logits)
        inter = (probs * sy).sum(dim=(-2, -1))
        sd = 1.0 - ((2.0 * inter + 1.0) / (probs.sum(dim=(-2, -1)) + sy.sum(dim=(-2, -1)) + 1.0)).mean()
        l2 = sum(((p - p0) ** 2).sum() for p, p0 in zip(params, orig))
        loss = 0.5 * bce + 0.5 * sd + l2_w * l2
        loss.backward()
        opt.step()

    torch.cuda.synchronize()
    adapt_ms = (time.perf_counter() - t0) * 1000.0

    fcomb.eval()
    preds = []
    with torch.no_grad():
        for qc in qry_caches:
            qf_l = []
            Dq = qc["feats"].shape[0]
            for i0 in range(0, Dq, 32):
                i1 = min(i0 + 32, Dq)
                qf = qc["feats"][i0:i1].cuda().float()
                qmu = qc["mu"][i0:i1].cuda().float()
                zq = qmu.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
                qin = torch.cat([qf, zq], dim=1)
                qf_l.append(torch.sigmoid(fcomb.last_layer(fcomb.layers(qin)))[:, 0].cpu().numpy())
            preds.append(np.concatenate(qf_l, axis=0))
    return preds, adapt_ms


def format_swap_block(title, mat):
    lines = [f"\n[{title}]", "          " + "  ".join(f"{r:>6}" for r in R_NAMES)]
    for a in range(4):
        lines.append(f"  th_{R_NAMES[a]}  " + " ".join(f"{mat[a, b]*100:6.2f}" for b in range(4)))
    sw14 = compute_swap_specificity(mat, 0, 3)
    sw34 = compute_swap_specificity(mat, 2, 3)
    sw13 = compute_swap_specificity(mat, 0, 2)
    diag = np.diag(mat)
    offd = (mat.sum() - diag.sum()) / 12.0
    lines.append(
        f"  >> Δ_swap(a1,a4)={sw14:+.3f}% | Δ_swap(a3,a4)={sw34:+.3f}% | "
        f"Δ_swap(a1,a3)={sw13:+.3f}% | diag-offdiag={(diag.mean()-offd)*100:+.3f}%"
    )
    return "\n".join(lines)


def main():
    t_all = time.time()
    splits = get_npc170_4fold_splits(seed=SEED, n_val=15, img_size=IMG_SIZE)
    print("Prepared 4-fold patient-disjoint splits over 120 unique NPC-170 3D patients.", flush=True)

    pers_map = {
        "Uniform-Platt": RoMAPPersonalizer(mode="platt_uniform", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV),
        "B0_ROI": RoMAPPersonalizer(mode="b0_roi", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV),
        "RoMAP-2D": RoMAPPersonalizer(mode="physics4", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV),
        "RoMAP-3D": RoMAPPersonalizer(mode="physics6_3d", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV),
    }

    methods = ["Uniform-Platt", "B0_ROI", "RoMAP-2D", "RoMAP-3D(t=0.5)", "RoMAP-3D(Bayes)", "Fcomb-Full-FT"]
    agg = {
        k: {m: {"ep_d": [], "ep_h": [], "ep_n2": [], "fpr": [], "fpx": [], "ece": [], "uece": [], "bri": [], "ms": [], "case_d": []} for m in methods}
        for k in K_LIST_PAT
    }
    z0_seen_d, z0_u_d, z0_u_h, z0_u_n2, z0_u_fpr, z0_u_fpx, z0_u_ece, z0_u_uece = [], [], [], [], [], [], [], []
    swap_k5 = {m: [] for m in ["RoMAP-2D", "RoMAP-3D(t=0.5)", "RoMAP-3D(Bayes)", "Fcomb-Full-FT"]}
    swap_full = {m: [] for m in ["RoMAP-2D", "RoMAP-3D(t=0.5)", "RoMAP-3D(Bayes)", "Fcomb-Full-FT"]}
    fold_diags = []
    tau_bayes_all = {k: [] for k in K_LIST_PAT}

    n_workers = min(16, os.cpu_count() or 8)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        for f in range(4):
            trn_vols, val_vols, tst_vols = splits[f]
            unseen_r = UNSEEN_BY_FOLD[f]
            seen_rs = tuple(r for r in range(4) if r != unseen_r)

            ckpt_path = train_stage1_fold(f, trn_vols, val_vols, seen_rs)
            net = _build_stage1_model()
            ck = safe_torch_load(ckpt_path, map_location="cpu")
            net.load_state_dict(ck["model"])
            net.eval()
            fcomb_tmpl = copy.deepcopy(net.fcomb).cpu()

            # Support pool = strictly out-of-sample val_vols (15 patients)
            sup_caches = precompute_vol_cache(net, val_vols)
            tst_caches = precompute_vol_cache(net, tst_vols)
            del net
            torch.cuda.empty_cache()

            sup_banks = {m: build_basis_bank_volnorm(p, sup_caches) for m, p in pers_map.items()}
            tst_banks = {m: build_basis_bank_volnorm(p, tst_caches) for m, p in pers_map.items()}

            tst_spacings = [c["spacing"] for c in tst_caches]
            tst_roi_list = [b["roi_bin"] for b in tst_banks["RoMAP-2D"]]
            tst_umap_list = [c["u_map"] for c in tst_caches]
            tst_gt_u = [c["masks"][:, unseen_r].numpy() for c in tst_caches]
            p0_list = [c["p_mean"][:, 0].numpy() for c in tst_caches]

            pmin = min(float(c["p_mean"].min().item()) for c in tst_caches)
            roi_f = float(np.mean([float(b["roi_bin"].mean().item()) for b in tst_banks["RoMAP-2D"]]))
            # 0-shot
            d_u, h_u, n2_u, fpr_u, fpx_u = eval_volumes_metrics(p0_list, tst_gt_u, tst_spacings, pool)
            ece_u, uece_u, _ = eval_calibration_all_slices(p0_list, tst_gt_u, tst_roi_list, tst_umap_list)
            z0_u_d.append(d_u); z0_u_h.append(h_u); z0_u_n2.append(n2_u)
            z0_u_fpr.append(fpr_u); z0_u_fpx.append(fpx_u); z0_u_ece.append(ece_u); z0_u_uece.append(uece_u)
            ds_seen = np.mean([[compute_3d_dice(p, c["masks"][:, r].numpy()) for p, c in zip(p0_list, tst_caches)] for r in seen_rs])
            z0_seen_d.append(ds_seen)
            fold_diags.append(
                f"  [F{f} | Unseen={R_NAMES[unseen_r]} | best_ep={ck.get('epoch')} val3D={ck.get('best_val_3d_dice',0)*100:.2f}%] "
                f"p_min={pmin:.6f} roi={roi_f:.4f} | 0-shot Seen={ds_seen*100:.2f}% Unseen={d_u.mean()*100:.2f}% EmpFPR={fpr_u:.1f}%"
            )
            print(fold_diags[-1], flush=True)

            def _record(k_val, mname, preds, ms_val, thresh_list=None, ece_override=None):
                d, h, n2, fpr, fpx = eval_volumes_metrics(preds, tst_gt_u, tst_spacings, pool, thresh_list=thresh_list)
                if ece_override is None:
                    ece, uece, bri = eval_calibration_all_slices(preds, tst_gt_u, tst_roi_list, tst_umap_list)
                else:
                    ece, uece, bri = ece_override
                s = agg[k_val][mname]
                s["ep_d"].append(float(d.mean())); s["ep_h"].append(float(h.mean())); s["ep_n2"].append(float(n2.mean()))
                s["fpr"].append(fpr); s["fpx"].append(fpx); s["ece"].append(ece); s["uece"].append(uece); s["bri"].append(bri)
                s["ms"].append(ms_val); s["case_d"].append(d)
                return (ece, uece, bri)

            n_sup = len(sup_caches)
            for k in K_LIST_PAT:
                for ep in range(N_EPISODES):
                    ci = np.random.RandomState(SEED + f * 1000 + ep * 101 + k * 7).choice(n_sup, size=k, replace=False).tolist()
                    for m in ["Uniform-Platt", "B0_ROI", "RoMAP-2D"]:
                        preds, _, ms = fit_and_predict_romap(pers_map[m], sup_banks[m], sup_caches, ci, unseen_r, tst_banks[m])
                        _record(k, m, preds, ms)

                    preds3, _, ms3 = fit_and_predict_romap(pers_map["RoMAP-3D"], sup_banks["RoMAP-3D"], sup_caches, ci, unseen_r, tst_banks["RoMAP-3D"])
                    cal3 = _record(k, "RoMAP-3D(t=0.5)", preds3, ms3)
                    taus = [bayes_expected_dice_thresh(p) for p in preds3]
                    tau_bayes_all[k].extend(taus)
                    _record(k, "RoMAP-3D(Bayes)", preds3, ms3, thresh_list=taus, ece_override=cal3)

                    preds_ft, ms_ft = run_fcomb_ft_patients(
                        fcomb_tmpl, [sup_caches[i] for i in ci], [sup_banks["RoMAP-2D"][i]["w_hat"] for i in ci],
                        unseen_r, tst_caches, steps=25, lr=2e-3, l2_w=0.02, seed=SEED + f * 100 + ep,
                    )
                    _record(k, "Fcomb-Full-FT", preds_ft, ms_ft)

            # 4x4 cross-rater swap matrix at K=5 (20 eps) & Full (15 out-of-sample patients)
            gt_all = [[c["masks"][:, b].numpy() for c in tst_caches] for b in range(4)]
            for m in ["RoMAP-2D", "RoMAP-3D(t=0.5)", "Fcomb-Full-FT"]:
                mats5 = []
                mats5_b = []
                for ep in range(N_EPISODES):
                    ci = np.random.RandomState(SEED + f * 1000 + ep * 101 + 5 * 7).choice(n_sup, size=5, replace=False).tolist()
                    mat = np.zeros((4, 4), dtype=np.float64)
                    mat_b = np.zeros((4, 4), dtype=np.float64)
                    for a in range(4):
                        if m == "Fcomb-Full-FT":
                            preds, _ = run_fcomb_ft_patients(
                                fcomb_tmpl, [sup_caches[i] for i in ci], [sup_banks["RoMAP-2D"][i]["w_hat"] for i in ci],
                                a, tst_caches, steps=25, lr=2e-3, l2_w=0.02, seed=SEED + f * 100 + ep * 10 + a,
                            )
                        else:
                            key = "RoMAP-3D" if "3D" in m else "RoMAP-2D"
                            preds, _, _ = fit_and_predict_romap(pers_map[key], sup_banks[key], sup_caches, ci, a, tst_banks[key])
                        if m == "RoMAP-3D(t=0.5)":
                            taus_a = [bayes_expected_dice_thresh(p) for p in preds]
                        for b in range(4):
                            mat[a, b] = np.mean([compute_3d_dice(p, g) for p, g in zip(preds, gt_all[b])])
                            if m == "RoMAP-3D(t=0.5)":
                                mat_b[a, b] = np.mean([compute_3d_dice(p, g, t) for p, g, t in zip(preds, gt_all[b], taus_a)])
                    mats5.append(mat)
                    if m == "RoMAP-3D(t=0.5)":
                        mats5_b.append(mat_b)
                swap_k5[m].append(np.mean(mats5, axis=0))
                if m == "RoMAP-3D(t=0.5)":
                    swap_k5["RoMAP-3D(Bayes)"].append(np.mean(mats5_b, axis=0))

                # Full = 15 out-of-sample support patients
                all_idx = list(range(n_sup))
                mat_f = np.zeros((4, 4), dtype=np.float64)
                mat_fb = np.zeros((4, 4), dtype=np.float64)
                for a in range(4):
                    if m == "Fcomb-Full-FT":
                        preds, _ = run_fcomb_ft_patients(
                            fcomb_tmpl, sup_caches, [b["w_hat"] for b in sup_banks["RoMAP-2D"]],
                            a, tst_caches, steps=50, lr=2e-3, l2_w=0.02, bs=48, seed=SEED + f * 10 + a,
                        )
                    else:
                        key = "RoMAP-3D" if "3D" in m else "RoMAP-2D"
                        preds, _, _ = fit_and_predict_romap(pers_map[key], sup_banks[key], sup_caches, all_idx, a, tst_banks[key])
                    if m == "RoMAP-3D(t=0.5)":
                        taus_a = [bayes_expected_dice_thresh(p) for p in preds]
                    for b in range(4):
                        mat_f[a, b] = np.mean([compute_3d_dice(p, g) for p, g in zip(preds, gt_all[b])])
                        if m == "RoMAP-3D(t=0.5)":
                            mat_fb[a, b] = np.mean([compute_3d_dice(p, g, t) for p, g, t in zip(preds, gt_all[b], taus_a)])
                swap_full[m].append(mat_f)
                if m == "RoMAP-3D(t=0.5)":
                    swap_full["RoMAP-3D(Bayes)"].append(mat_fb)

            del sup_caches, tst_caches, sup_banks, tst_banks, fcomb_tmpl
            torch.cuda.empty_cache()
            print(f"Completed NPC-170 4-Fold LORO fold {f} ({time.time()-t_all:.0f}s)", flush=True)

    # Build unified report over N = 120 unique blind 3D patients
    def _fep(vals):
        return np.array(vals, dtype=np.float64).reshape(4, N_EPISODES).mean(axis=0)

    def _fcase(lst):
        return np.concatenate([np.mean(lst[fi * N_EPISODES : (fi + 1) * N_EPISODES], axis=0) for fi in range(4)])

    lines = [
        "EXPERIMENT 10 (TRACK 1): NPC-170 4-FOLD PATIENT x LORO JOINT CV (N=120 UNIQUE 3D PATIENTS)",
        "Split: 75 Stage-I train / 15 out-of-sample val+support / 30 blind test per fold (0 overlap); rotates unseen a4,a3,a2,a1",
        f"Convex config: volume_level=True, zero-shot RIGA+ priors (la={LOCKED_LA}, lb={LOCKED_LB}, lv={LOCKED_LV}); 0 NPC tuning\n",
        "[Per-Fold Convergence & 0-shot Diagnostics]",
    ] + fold_diags + [
        f"\n[0-shot Consensus Aggregate (N=120 Blind 3D Patients)]",
        f"  Seen (3 doctors avg)  : 3D-Dice={np.mean(z0_seen_d)*100:.2f}%",
        f"  Unseen (rotated a1..4): 3D-Dice={np.concatenate(z0_u_d).mean()*100:.2f}% | HD95={np.concatenate(z0_u_h).mean():.2f}mm | "
        f"NSD@2mm={np.concatenate(z0_u_n2).mean()*100:.2f}% | EmpFPR={np.mean(z0_u_fpr):.1f}% ({np.mean(z0_u_fpx):.1f}px) | "
        f"ROI-ECE={np.mean(z0_u_ece):.4f} | U-ECE={np.mean(z0_u_uece):.4f}",
        "\n" + "=" * 112,
        "UNSEEN REAL CLINICIANS (ROTATED a1..a4): K = 1, 2, 3, 5 WHOLE 3D PATIENTS (20 EPISODES x 4 FOLDS)",
        "=" * 112,
    ]

    comp = ["Uniform-Platt", "B0_ROI", "RoMAP-2D", "Fcomb-Full-FT"]
    for ref_m in ["RoMAP-3D(t=0.5)", "RoMAP-3D(Bayes)"]:
        raw_p = {t: [paired_stats_summary(_fcase(agg[k][ref_m]["case_d"]), _fcase(agg[k][t]["case_d"]))[3] for k in K_LIST_PAT] for t in comp}
        if ref_m == "RoMAP-3D(t=0.5)":
            holm_t05 = {t: holm_bonferroni(raw_p[t]) for t in comp}
        else:
            holm_bay = {t: holm_bonferroni(raw_p[t]) for t in comp}

    for ik, k in enumerate(K_LIST_PAT):
        lines.append(f"\n--- K = {k} 3D patient(s) (Bayes mean tau*={np.mean(tau_bayes_all[k]):.3f}) ---")
        for m in methods:
            s = agg[k][m]
            ep_d = _fep(s["ep_d"]); ep_h = _fep(s["ep_h"]); ep_n2 = _fep(s["ep_n2"])
            lines.append(
                f"  [{m:<15}] 3D-Dice={ep_d.mean()*100:.2f}±{ep_d.std()*100:.2f}% | HD95={ep_h.mean():.2f}mm | "
                f"NSD@2mm={ep_n2.mean()*100:.2f}% | EmpFPR={np.mean(s['fpr']):.1f}% ({np.mean(s['fpx']):.1f}px) | "
                f"ROI-ECE={np.mean(s['ece']):.4f} | U-ECE={np.mean(s['uece']):.4f} | Adapt={np.mean(s['ms']):.1f}ms"
            )
        for t in comp:
            st = paired_stats_summary(_fcase(agg[k]["RoMAP-3D(t=0.5)"]["case_d"]), _fcase(agg[k][t]["case_d"]))
            lines.append(
                f"  >> RoMAP-3D(t=0.5) vs {t:<13}: Δ={st[0]*100:+.2f}% 95%CI=[{st[1]*100:+.2f}%, {st[2]*100:+.2f}%] | r={st[4]:+.3f} | p_holm={holm_t05[t][ik]:.2e}"
            )
        for t in comp:
            st = paired_stats_summary(_fcase(agg[k]["RoMAP-3D(Bayes)"]["case_d"]), _fcase(agg[k][t]["case_d"]))
            lines.append(
                f"  >> RoMAP-3D(Bayes) vs {t:<13}: Δ={st[0]*100:+.2f}% 95%CI=[{st[1]*100:+.2f}%, {st[2]*100:+.2f}%] | r={st[4]:+.3f} | p_holm={holm_bay[t][ik]:.2e}"
            )

    lines.append("\n" + "=" * 112)
    lines.append("REAL-CLINICIAN 4x4 CROSS-RATER SWAP AUDIT (AVERAGED OVER 4 FOLDS, N=120 UNIQUE BLIND PATIENTS)")
    lines.append("=" * 112)
    for m in ["RoMAP-2D", "RoMAP-3D(t=0.5)", "RoMAP-3D(Bayes)", "Fcomb-Full-FT"]:
        lines.append(format_swap_block(f"{m} | K = 5 out-of-sample 3D patients", np.mean(swap_k5[m], axis=0)))
    for m in ["RoMAP-2D", "RoMAP-3D(t=0.5)", "RoMAP-3D(Bayes)", "Fcomb-Full-FT"]:
        lines.append(format_swap_block(f"{m} | Full = 15 out-of-sample 3D patients", np.mean(swap_full[m], axis=0)))

    lines.append(f"\nElapsed: {time.time() - t_all:.1f}s\n")
    rep = "\n".join(lines)
    print(rep)
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(rep)
    print(f"Saved report to {OUT_REPORT}")


if __name__ == "__main__":
    main()
