"""Experiment 10 (Phase A): NPC-170 1-fold Go/No-Go (Seen [a1,a2,a3] -> Unseen [a4]).

Evaluates RoMAP-2D (4p) vs RoMAP-3D (6p) vs Uniform-Platt, B0_ROI, and Fcomb-Full-FT
on the 20 strictly blind 3D validation patients (3D Dice, physical HD95/NSD@2mm,
ROI-ECE, U-ECE, empty-slice EmpFPR, latency, and 4x4 cross-rater Δ_swap).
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
    compute_roi_ece_and_brier,
    compute_swap_specificity,
    compute_uncertain_ece,
    holm_bonferroni,
    paired_stats_summary,
)
from romap_seg.npc170_dataset import NPC170SliceTrainDataset, get_npc170_splits
from romap_seg.personalizer import RoMAPPersonalizer, compute_3d_z_context, safe_torch_load
from utils.utils import rand_seed

OUT_REPORT = os.path.join(REPORT_DIR, "10_npc170_phaseA.txt")
SAVE_DIR = "../models/NPC170_S1_DDC_holdout_a4"
CKPT_NAME = "UCSPersona1_NPC_f0_best.pth"

SEED = 1337
SEEN_RATERS = (0, 1, 2)  # a1, a2, a3
UNSEEN_RATER = 3         # a4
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
        num_experts=len(SEEN_RATERS),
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
    """pred_vol, gt_vol: (D, H, W) numpy or torch -> scalar binary 3D Dice."""
    pb = pred_vol > thresh
    gb = gt_vol > 0.5
    if isinstance(pb, torch.Tensor):
        inter = float((pb & gb).sum().item())
        denom = float(pb.sum().item() + gb.sum().item())
    else:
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
    hd95 = float(np.percentile(all_d, 95))
    nsd = float(0.5 * ((d_pg <= tol_mm).mean() + (d_gp <= tol_mm).mean()))
    return hd95, nsd


def compute_empty_slice_stats(pred_vol, gt_vol, thresh=0.5):
    """Returns (n_empty, n_fp_slices, sum_fp_pixels) for one 3D patient volume."""
    pb = (pred_vol > thresh)
    gb = (gt_vol > 0.5)
    g_sums = gb.reshape(gb.shape[0], -1).sum(axis=1)
    p_sums = pb.reshape(pb.shape[0], -1).sum(axis=1)
    emp = (g_sums == 0)
    n_emp = int(emp.sum())
    if n_emp == 0:
        return 0, 0, 0.0
    fp_px = p_sums[emp]
    return n_emp, int((fp_px > 0).sum()), float(fp_px.sum())


def eval_volumes_metrics(pred_list, gt_list, spacings, pool, tol_mm=2.0):
    """Evaluate 3D Dice, physical HD95(mm), NSD@2mm, and empty-slice FPR across N patients."""
    dices = np.array([compute_3d_dice(p, g) for p, g in zip(pred_list, gt_list)], dtype=np.float64)
    tasks = [((p > 0.5), (g > 0.5), sp, tol_mm) for p, g, sp in zip(pred_list, gt_list, spacings)]
    surf = pool.map(_surface_3d_worker, tasks)
    hd95s = np.array([x[0] for x in surf], dtype=np.float64)
    nsds = np.array([x[1] for x in surf], dtype=np.float64)
    tot_emp, tot_fp_sl, tot_fp_px = 0, 0, 0.0
    for p, g in zip(pred_list, gt_list):
        ne, nfp, px = compute_empty_slice_stats(p, g)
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
        z_ctx = compute_3d_z_context(pm)  # (D, 2, 1, 1)
        caches.append(
            {
                "pid": v["pid"],
                "imgs": imgs,
                "masks": v["masks"],      # (D, 4, H, W)
                "spacing": v["spacing"],
                "p_mean": pm,             # (D, 1, H, W)
                "u_map": um,              # (D, 1, H, W)
                "z_ctx": z_ctx,           # (D, 2, 1, 1)
                "feats": torch.cat(ft_l, dim=0),  # (D, 16, H, W) fp16
                "mu": torch.cat(mu_l, dim=0),     # (D, 6)
            }
        )
    return caches


def train_stage1_if_needed(sub_vols, val_vols):
    os.makedirs(SAVE_DIR, exist_ok=True)
    ckpt_path = os.path.join(SAVE_DIR, CKPT_NAME)
    if os.path.exists(ckpt_path):
        print(f"Found cached Stage-I checkpoint: {ckpt_path}", flush=True)
        return ckpt_path

    rand_seed(SEED)
    train_ds = NPC170SliceTrainDataset(sub_vols, seen_raters=SEEN_RATERS, augment=True)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, drop_last=False
    )
    print(f"Training Stage-I UCSPersona on {len(sub_vols)} patients ({len(train_ds)} 2D slices), Seen={R_NAMES[:3]}", flush=True)

    net = _build_stage1_model()
    net.freeze_stage2_heads()
    gdl_fn = GeneralizedDiceLoss(normalization="sigmoid")
    train_args = SimpleNamespace(prior_sample_num=10, beta=0.5)
    optimizer = torch.optim.Adam(net.get_stage_parameters(stage=1), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_val = -1.0
    t_start = time.time()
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
            pmins, pmaxs, umaxs, rois = [], [], [], []
            with torch.no_grad():
                for v in val_vols:
                    p_l, u_l = [], []
                    for i0 in range(0, v["imgs"].shape[0], 32):
                        i1 = min(i0 + 32, v["imgs"].shape[0])
                        _, _, _, pm, um = net.extract_stage1_rulers(v["imgs"][i0:i1].cuda())
                        p_l.append(pm.cpu())
                        u_l.append(um.cpu())
                    pm_v = torch.cat(p_l, dim=0)[:, 0]  # (D, H, W)
                    um_v = torch.cat(u_l, dim=0)[:, 0]
                    pmins.append(float(pm_v.min().item()))
                    pmaxs.append(float(pm_v.max().item()))
                    umaxs.append(float(um_v.max().item()))
                    roi_v = F.max_pool2d((pm_v.unsqueeze(1) > 0.01).float(), kernel_size=7, stride=1, padding=3)
                    rois.append(float(roi_v.mean().item()))
                    d_rs = [compute_3d_dice(pm_v.numpy(), v["masks"][:, r].numpy()) for r in SEEN_RATERS]
                    val_dices.append(float(np.mean(d_rs)))

            vm = float(np.mean(val_dices))
            if vm > best_val:
                best_val = vm
                torch.save(
                    {"epoch": ep + 1, "best_val_3d_dice": best_val, "seen_raters": SEEN_RATERS, "model": net.state_dict()},
                    ckpt_path,
                )
            if (ep + 1) in (10, 20, 40, 60, EPOCHS):
                print(
                    f"  [NPC-S1 Ep {ep+1:02d}/{EPOCHS}] Loss={ep_loss/max(n_steps,1):.4f} | "
                    f"Val3DDice={vm*100:.2f}% (Best={best_val*100:.2f}%) | "
                    f"p=[{min(pmins):.5f},{max(pmaxs):.4f}] | roi={np.mean(rois):.4f} | umax={max(umaxs):.4f} | "
                    f"{time.time()-t_start:.0f}s",
                    flush=True,
                )
    del net
    torch.cuda.empty_cache()
    return ckpt_path


def run_fcomb_ft_patients(fcomb_template, sup_caches, sup_w_list, rater_idx, qry_caches, steps=25, lr=2e-3, l2_w=0.02, bs=48, seed=1337):
    """Fine-tune ONLY frozen Stage-I `fcomb` on K patients' slices (white-box neural baseline)."""
    sup_f = torch.cat([c["feats"] for c in sup_caches], dim=0)     # CPU fp16
    sup_mu = torch.cat([c["mu"] for c in sup_caches], dim=0)       # CPU fp32
    sup_w = torch.cat(sup_w_list, dim=0)                           # CPU fp32 (N, 1, H, W)
    sup_y = torch.cat([c["masks"][:, rater_idx] for c in sup_caches], dim=0)  # CPU fp32 (N, H, W)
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
        if N <= bs:
            bi = np.arange(N)
        else:
            bi = rng.choice(N, size=bs, replace=False)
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


def build_basis_bank(pers, caches):
    """Build per-patient basis dict on CPU to keep VRAM minimal."""
    bank = []
    for c in caches:
        with torch.no_grad():
            b = pers.build_bases(c["imgs"].cuda(), c["p_mean"].cuda(), c["u_map"].cuda(), z_ctx=c["z_ctx"].cuda())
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


def format_swap_block(title, mat, thetas=None):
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
    if thetas is not None:
        lines.append("  Mean fitted theta per rater:")
        for a in range(4):
            lines.append(f"    {R_NAMES[a]}: " + np.array2string(thetas[a], precision=3, suppress_small=True))
    return "\n".join(lines)


def main():
    t_all = time.time()
    sub_vols, val_vols, tst_vols = get_npc170_splits(seed=SEED, n_val=15, img_size=IMG_SIZE)
    print(f"Loaded NPC-170: subtrain={len(sub_vols)} pts, val={len(val_vols)} pts, blind_test={len(tst_vols)} pts", flush=True)

    ckpt_path = train_stage1_if_needed(sub_vols, val_vols)
    net = _build_stage1_model()
    ck = safe_torch_load(ckpt_path, map_location="cpu")
    net.load_state_dict(ck["model"])
    net.eval()
    fcomb_tmpl = copy.deepcopy(net.fcomb).cpu()
    print(f"Loaded best Stage-I ckpt (ep={ck.get('epoch')}, best_val_3d_dice={ck.get('best_val_3d_dice', 0)*100:.2f}%)", flush=True)

    sub_caches = precompute_vol_cache(net, sub_vols)
    tst_caches = precompute_vol_cache(net, tst_vols)
    del net
    torch.cuda.empty_cache()

    pers_unif = RoMAPPersonalizer(mode="platt_uniform", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV)
    pers_b0 = RoMAPPersonalizer(mode="b0_roi", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV)
    pers_2d = RoMAPPersonalizer(mode="physics4", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV)
    pers_3d = RoMAPPersonalizer(mode="physics6_3d", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV)

    sub_banks = {
        "Uniform-Platt": build_basis_bank(pers_unif, sub_caches),
        "B0_ROI": build_basis_bank(pers_b0, sub_caches),
        "RoMAP-2D": build_basis_bank(pers_2d, sub_caches),
        "RoMAP-3D": build_basis_bank(pers_3d, sub_caches),
    }
    tst_banks = {
        "Uniform-Platt": build_basis_bank(pers_unif, tst_caches),
        "B0_ROI": build_basis_bank(pers_b0, tst_caches),
        "RoMAP-2D": build_basis_bank(pers_2d, tst_caches),
        "RoMAP-3D": build_basis_bank(pers_3d, tst_caches),
    }
    pers_map = {
        "Uniform-Platt": pers_unif,
        "B0_ROI": pers_b0,
        "RoMAP-2D": pers_2d,
        "RoMAP-3D": pers_3d,
    }

    tst_spacings = [c["spacing"] for c in tst_caches]
    tst_roi_list = [b["roi_bin"] for b in tst_banks["RoMAP-2D"]]
    tst_umap_list = [c["u_map"] for c in tst_caches]
    tst_gt_u = [c["masks"][:, UNSEEN_RATER].numpy() for c in tst_caches]
    p0_list = [c["p_mean"][:, 0].numpy() for c in tst_caches]

    diag_pmin = min(float(c["p_mean"].min().item()) for c in tst_caches)
    diag_pmax = max(float(c["p_mean"].max().item()) for c in tst_caches)
    diag_roi = float(np.mean([float(b["roi_bin"].mean().item()) for b in tst_banks["RoMAP-2D"]]))
    diag_umax = max(float(c["u_map"].max().item()) for c in tst_caches)

    n_workers = min(16, os.cpu_count() or 8)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        # 0-shot Seen & Unseen diagnostics
        lines = [
            "EXPERIMENT 10 (PHASE A): NPC-170 1-FOLD GO/NO-GO [Seen a1,a2,a3 -> Unseen a4]",
            f"Data: {len(sub_vols)} subtrain / {len(val_vols)} val (from training/), {len(tst_vols)} blind 3D test (from validation/)",
            f"Model: UCSPersona Stage-I DDC (epochs={EPOCHS}, lr={LR}, img_size={IMG_SIZE}, best_ep={ck.get('epoch')}, val3D={ck.get('best_val_3d_dice',0)*100:.2f}%)",
            f"Priors: zero-shot transferred from RIGA+ Cup (la={LOCKED_LA}, lb={LOCKED_LB}, lv={LOCKED_LV}); 0 NPC tuning",
            f"Test Diag: p_mean=[{diag_pmin:.6f}, {diag_pmax:.4f}] | roi_bin_frac={diag_roi:.4f} | u_map_max={diag_umax:.4f}",
            "\n[0-shot Consensus Baseline on 20 Blind 3D Test Patients]",
        ]
        for r in range(4):
            gt_r = [c["masks"][:, r].numpy() for c in tst_caches]
            d, h, n2, fpr, fpx = eval_volumes_metrics(p0_list, gt_r, tst_spacings, pool)
            ece, uece, bri = eval_calibration_all_slices(p0_list, gt_r, tst_roi_list, tst_umap_list)
            tag = "UNSEEN" if r == UNSEEN_RATER else "SEEN  "
            lines.append(
                f"  [{R_NAMES[r]} | {tag}] 3D-Dice={d.mean()*100:.2f}% | HD95={h.mean():.2f}mm | NSD@2mm={n2.mean()*100:.2f}% | "
                f"EmpFPR={fpr:.1f}% ({fpx:.1f}px) | ROI-ECE={ece:.4f} | U-ECE={uece:.4f} | Brier={bri:.4f}"
            )

        # Part 3: Few-shot K = 1, 2, 3, 5 whole 3D patients for Unseen a4
        methods = ["Uniform-Platt", "B0_ROI", "RoMAP-2D", "RoMAP-3D", "Fcomb-Full-FT"]
        agg = {
            k: {m: {"ep_d": [], "ep_h": [], "ep_n2": [], "fpr": [], "fpx": [], "ece": [], "uece": [], "bri": [], "ms": [], "case_d": []} for m in methods}
            for k in K_LIST_PAT
        }
        n_sup_pat = len(sub_caches)

        for k in K_LIST_PAT:
            for ep in range(N_EPISODES):
                ci = np.random.RandomState(SEED + ep * 101 + k * 7).choice(n_sup_pat, size=k, replace=False).tolist()
                for m in ["Uniform-Platt", "B0_ROI", "RoMAP-2D", "RoMAP-3D"]:
                    preds, _, ms = fit_and_predict_romap(pers_map[m], sub_banks[m], sub_caches, ci, UNSEEN_RATER, tst_banks[m])
                    d, h, n2, fpr, fpx = eval_volumes_metrics(preds, tst_gt_u, tst_spacings, pool)
                    ece, uece, bri = eval_calibration_all_slices(preds, tst_gt_u, tst_roi_list, tst_umap_list)
                    s = agg[k][m]
                    s["ep_d"].append(float(d.mean())); s["ep_h"].append(float(h.mean())); s["ep_n2"].append(float(n2.mean()))
                    s["fpr"].append(fpr); s["fpx"].append(fpx); s["ece"].append(ece); s["uece"].append(uece); s["bri"].append(bri)
                    s["ms"].append(ms); s["case_d"].append(d)

                # Fcomb-Full-FT using RoMAP-2D w_hat
                sup_c_k = [sub_caches[i] for i in ci]
                sup_w_k = [sub_banks["RoMAP-2D"][i]["w_hat"] for i in ci]
                preds_ft, ms_ft = run_fcomb_ft_patients(
                    fcomb_tmpl, sup_c_k, sup_w_k, UNSEEN_RATER, tst_caches, steps=25, lr=2e-3, l2_w=0.02, seed=SEED + ep
                )
                d, h, n2, fpr, fpx = eval_volumes_metrics(preds_ft, tst_gt_u, tst_spacings, pool)
                ece, uece, bri = eval_calibration_all_slices(preds_ft, tst_gt_u, tst_roi_list, tst_umap_list)
                s = agg[k]["Fcomb-Full-FT"]
                s["ep_d"].append(float(d.mean())); s["ep_h"].append(float(h.mean())); s["ep_n2"].append(float(n2.mean()))
                s["fpr"].append(fpr); s["fpx"].append(fpx); s["ece"].append(ece); s["uece"].append(uece); s["bri"].append(bri)
                s["ms"].append(ms_ft); s["case_d"].append(d)
            print(f"Finished Unseen a4 K={k} patients ({N_EPISODES} episodes, {time.time()-t_all:.0f}s)", flush=True)

        lines.append("\n" + "=" * 108)
        lines.append("UNSEEN RATER a4: FEW-SHOT 3D ADAPTATION (K = 1, 2, 3, 5 WHOLE 3D PATIENTS, 20 EPISODES)")
        lines.append("=" * 108)
        comp = ["Uniform-Platt", "B0_ROI", "RoMAP-2D", "Fcomb-Full-FT"]
        raw_p = {t: [] for t in comp}
        st_store = {}
        for k in K_LIST_PAT:
            r3_cd = np.mean(agg[k]["RoMAP-3D"]["case_d"], axis=0)
            st_store[k] = {}
            for t in comp:
                st = paired_stats_summary(r3_cd, np.mean(agg[k][t]["case_d"], axis=0))
                st_store[k][t] = st
                raw_p[t].append(st[3])
        holm_p = {t: holm_bonferroni(raw_p[t]) for t in comp}

        for ik, k in enumerate(K_LIST_PAT):
            lines.append(f"\n--- K = {k} 3D patient(s) ---")
            for m in methods:
                s = agg[k][m]
                lines.append(
                    f"  [{m:<13}] 3D-Dice={np.mean(s['ep_d'])*100:.2f}±{np.std(s['ep_d'])*100:.2f}% | "
                    f"HD95={np.mean(s['ep_h']):.2f}mm | NSD@2mm={np.mean(s['ep_n2'])*100:.2f}% | "
                    f"EmpFPR={np.mean(s['fpr']):.1f}% ({np.mean(s['fpx']):.1f}px) | "
                    f"ROI-ECE={np.mean(s['ece']):.4f} | U-ECE={np.mean(s['uece']):.4f} | Adapt={np.mean(s['ms']):.1f}ms"
                )
            for t in comp:
                st = st_store[k][t]
                lines.append(
                    f"  >> RoMAP-3D vs {t:<13}: Δ={st[0]*100:+.2f}% 95%CI=[{st[1]*100:+.2f}%, {st[2]*100:+.2f}%] | "
                    f"r={st[4]:+.3f} | p_holm={holm_p[t][ik]:.2e}"
                )

        # Part 4: Real-clinician 4x4 Cross-Rater Swap Matrix at K=5 patients & Full (85 patients)
        lines.append("\n" + "=" * 108)
        lines.append("REAL-CLINICIAN 4x4 CROSS-RATER SWAP AUDIT (3D DICE %, rows=fitted doctor, cols=GT doctor)")
        lines.append("=" * 108)
        gt_all = [[c["masks"][:, b].numpy() for c in tst_caches] for b in range(4)]

        # K=5 patients (20 episodes)
        for m in ["RoMAP-2D", "RoMAP-3D", "Fcomb-Full-FT"]:
            mats = []
            for ep in range(N_EPISODES):
                ci = np.random.RandomState(SEED + ep * 101 + 5 * 7).choice(n_sup_pat, size=5, replace=False).tolist()
                mat = np.zeros((4, 4), dtype=np.float64)
                for a in range(4):
                    if m == "Fcomb-Full-FT":
                        preds, _ = run_fcomb_ft_patients(
                            fcomb_tmpl, [sub_caches[i] for i in ci], [sub_banks["RoMAP-2D"][i]["w_hat"] for i in ci],
                            a, tst_caches, steps=25, lr=2e-3, l2_w=0.02, seed=SEED + ep * 10 + a,
                        )
                    else:
                        preds, _, _ = fit_and_predict_romap(pers_map[m], sub_banks[m], sub_caches, ci, a, tst_banks[m])
                    for b in range(4):
                        mat[a, b] = np.mean([compute_3d_dice(p, g) for p, g in zip(preds, gt_all[b])])
                mats.append(mat)
            lines.append(format_swap_block(f"{m} | K = 5 3D patients (20 eps)", np.mean(mats, axis=0)))
            print(f"Finished 4x4 swap K=5 for {m} ({time.time()-t_all:.0f}s)", flush=True)

        # Full 85 subtrain patients
        all_idx = list(range(n_sup_pat))
        for m in ["RoMAP-2D", "RoMAP-3D", "Fcomb-Full-FT"]:
            mat = np.zeros((4, 4), dtype=np.float64)
            ths = []
            for a in range(4):
                if m == "Fcomb-Full-FT":
                    preds, _ = run_fcomb_ft_patients(
                        fcomb_tmpl, sub_caches, [b["w_hat"] for b in sub_banks["RoMAP-2D"]],
                        a, tst_caches, steps=100, lr=2e-3, l2_w=0.02, bs=48, seed=SEED + a,
                    )
                else:
                    preds, th, _ = fit_and_predict_romap(pers_map[m], sub_banks[m], sub_caches, all_idx, a, tst_banks[m])
                    ths.append(th)
                for b in range(4):
                    mat[a, b] = np.mean([compute_3d_dice(p, g) for p, g in zip(preds, gt_all[b])])
            lines.append(
                format_swap_block(
                    f"{m} | Full = {n_sup_pat} 3D patients",
                    mat,
                    thetas=(np.stack(ths, axis=0) if ths else None),
                )
            )
            print(f"Finished 4x4 swap Full for {m} ({time.time()-t_all:.0f}s)", flush=True)

    lines.append(f"\nElapsed: {time.time() - t_all:.1f}s\n")
    rep = "\n".join(lines)
    print(rep)
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(rep)
    print(f"Saved report to {OUT_REPORT}")


if __name__ == "__main__":
    main()
