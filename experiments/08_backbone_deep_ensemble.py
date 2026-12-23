"""Experiment 08: Backbone-agnostic plug-and-play test on converged 5x ResNet-34 U-Net Deep Ensemble (ZERO VAE/fcomb/DDC)."""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from romap_seg.paths import REPORT_DIR, setup_runtime

setup_runtime(chdir_legacy=True)

from romap_seg.baselines import run_cm_global_ft
from romap_seg.eval_core import K_LIST, N_EPISODES
from romap_seg.metrics import (
    compute_dice_per_case,
    compute_roi_ece_and_brier,
    compute_surface_metrics_parallel,
    compute_uncertain_ece,
    holm_bonferroni,
    paired_stats_summary,
)

import copy
import multiprocessing as mp
import os
import shutil
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset



from configs.config import Config
from dataloader.riga_dataset import RigaPlusSpliter, preprocess_riga_batch
from romap_seg.personalizer import ConvexPhysicsPersonalizer, safe_torch_load
from pionono_models.model_headless import UnetHeadless
from utils.utils import rand_seed

OUT_REPORT = os.path.join(REPORT_DIR, "08_backbone_deep_ensemble.txt")
os.makedirs(os.path.dirname(OUT_REPORT), exist_ok=True)

M_MEMBERS = 5
EPOCHS = 60
LR = 1e-3
LOCKED_LA = 0.8
LOCKED_LB = 0.2
LOCKED_LV = 1.5


class EnsembleUnetMember(nn.Module):
    """Standard deterministic ResNet-34 U-Net (ZERO VAE, ZERO DDC, ZERO fcomb)."""

    def __init__(self, input_channels=3):
        super().__init__()
        self.backbone = UnetHeadless(input_channels)
        self.head = nn.Conv2d(16, 1, kernel_size=1)
        nn.init.constant_(self.head.bias, -2.0)

    def forward(self, x, return_feats=False):
        feats = self.backbone(x)
        logits = self.head(feats)
        return (logits, feats) if return_feats else logits


def train_member(fold_idx, member_idx, save_dir, protocol, opt, spliter):
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, f"Ens_f{fold_idx}_m{member_idx}_best.pth")
    if os.path.exists(ckpt_path):
        print(f"Found cached member {ckpt_path}", flush=True)
        return ckpt_path

    train_loader, val_loader, _ = spliter.get_datasets(fold_idx=fold_idx)
    seed = opt.RANDOM_SEED + fold_idx * 100 + member_idx * 17
    rand_seed(seed)
    rng = np.random.RandomState(seed)

    model = EnsembleUnetMember(input_channels=3).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    use_new_amp = hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
    scaler = torch.amp.GradScaler("cuda") if use_new_amp else torch.cuda.amp.GradScaler()

    best_val = -1.0
    for ep in range(EPOCHS):
        model.train()
        ep_loss = 0.0
        n_steps = 0
        for patch, masks, _ in train_loader:
            pt, mt = preprocess_riga_batch(patch, masks, training=True)
            pt_c = pt.cuda(non_blocking=True)
            B = pt_c.shape[0]
            # Standard multi-rater ensemble supervision: sample 1 seen rater per image
            r_idx = torch.from_numpy(rng.randint(0, 4, size=B)).long()
            y_c = mt[torch.arange(B), r_idx].cuda(non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            ctx_amp = torch.amp.autocast("cuda") if use_new_amp else torch.cuda.amp.autocast()
            with ctx_amp:
                logits = model(pt_c).squeeze(1)
                bce = F.binary_cross_entropy_with_logits(logits, y_c)
                probs = torch.sigmoid(logits)
                inter = (probs * y_c).sum(dim=(-2, -1))
                sd = (1.0 - (2.0 * inter + 1.0) / (probs.sum(dim=(-2, -1)) + y_c.sum(dim=(-2, -1)) + 1.0)).mean()
                loss = 0.5 * bce + 0.5 * sd

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            ep_loss += float(loss.detach().item())
            n_steps += 1

        scheduler.step()

        if (ep + 1) % 5 == 0 or (ep + 1) == EPOCHS:
            model.eval()
            vd_list = []
            with torch.no_grad():
                for patch, masks, _ in val_loader:
                    pt, mt = preprocess_riga_batch(patch, masks, training=False)
                    pr = torch.sigmoid(model(pt.cuda()))
                    cons_gt = (mt[:, :4].mean(dim=1, keepdim=True) > 0.5).float()
                    vd_list.append(float(compute_dice_per_case(pr.cpu(), cons_gt).mean()))
            val_d = float(np.mean(vd_list))
            if val_d > best_val:
                best_val = val_d
                torch.save({"epoch": ep + 1, "best_val_dice": best_val, "model": model.state_dict()}, ckpt_path)
            if (ep + 1) in (20, 40, EPOCHS):
                print(
                    f"  [Ens {protocol} F{fold_idx} M{member_idx} Ep {ep+1:02d}] Loss={ep_loss/max(n_steps,1):.4f} | "
                    f"ValConsDice={val_d*100:.2f}% (Best={best_val*100:.2f}%)",
                    flush=True,
                )
    del model
    return ckpt_path


@torch.no_grad()
def precompute_ensemble_cache(members, dataset, indices=None, loader=None, batch_size=32):
    if loader is None:
        loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False)
    raw_items = list(loader)
    all_patch = torch.cat([x[0] for x in raw_items], dim=0)
    all_masks = torch.cat([x[1] for x in raw_items], dim=0)

    imgs_l, msks_l, pm_l, um_l, feats_l = [], [], [], [], []
    for i0 in range(0, all_patch.shape[0], batch_size):
        i1 = min(i0 + batch_size, all_patch.shape[0])
        pt, mt = preprocess_riga_batch(all_patch[i0:i1], all_masks[i0:i1], training=False)
        pt_c = pt.cuda()
        pr_m_list, ft_m_list = [], []
        for mem in members:
            lg, ft = mem(pt_c, return_feats=True)
            pr_m_list.append(torch.sigmoid(lg))
            ft_m_list.append(ft)
        pr_stack = torch.stack(pr_m_list, dim=0)  # (M, B, 1, H, W)
        ft_stack = torch.stack(ft_m_list, dim=1)  # (B, M, 16, H, W)
        p_mean = pr_stack.mean(dim=0)
        u_map = pr_stack.var(dim=0, unbiased=False)
        imgs_l.append(pt.cpu())
        msks_l.append(mt.cpu())
        pm_l.append(p_mean.cpu())
        um_l.append(u_map.cpu())
        feats_l.append(ft_stack.cpu().half())

    return {
        "imgs": torch.cat(imgs_l, dim=0),
        "masks": torch.cat(msks_l, dim=0),
        "p_mean": torch.cat(pm_l, dim=0),
        "u_map": torch.cat(um_l, dim=0),
        "feats5": torch.cat(feats_l, dim=0),  # (N, M, 16, H, W) float16
    }


def run_ensemble_head_ft(head_templates, sup_feats5, sup_w_hat, sup_y, qry_feats5, steps=40, lr=2e-2, l2_w=1e-3):
    """Fine-tunes all 5 ensemble 1x1 heads (5*17 = 85 params) jointly on K support scans."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    heads = nn.ModuleList([copy.deepcopy(h).cuda() for h in head_templates])
    for p in heads.parameters():
        p.requires_grad_(True)
    orig = [p.detach().clone() for p in heads.parameters()]
    opt = torch.optim.Adam(heads.parameters(), lr=lr)

    sf = sup_feats5.cuda().float()
    wf = sup_w_hat.squeeze(1)

    for _ in range(steps):
        opt.zero_grad()
        pr_m = torch.stack([torch.sigmoid(heads[m](sf[:, m]).squeeze(1)) for m in range(len(heads))], dim=0)
        p_ens = pr_m.mean(dim=0).clamp(1e-5, 1.0 - 1e-5)
        bce = -(sup_y * torch.log(p_ens) + (1.0 - sup_y) * torch.log(1.0 - p_ens))
        bce_l = (wf * bce).sum(dim=(-2, -1)).mean()
        inter = (p_ens * sup_y).sum(dim=(-2, -1))
        sd = 1.0 - ((2.0 * inter + 1.0) / (p_ens.sum(dim=(-2, -1)) + sup_y.sum(dim=(-2, -1)) + 1.0)).mean()
        l2 = sum(((p - p0) ** 2).sum() for p, p0 in zip(heads.parameters(), orig))
        loss = 0.5 * bce_l + 0.5 * sd + l2_w * l2
        loss.backward()
        opt.step()

    torch.cuda.synchronize()
    adapt_ms = (time.perf_counter() - t0) * 1000.0

    preds = []
    with torch.no_grad():
        for i0 in range(0, qry_feats5.shape[0], 32):
            i1 = min(i0 + 32, qry_feats5.shape[0])
            qf = qry_feats5[i0:i1].cuda().float()
            pr_m = torch.stack([torch.sigmoid(heads[m](qf[:, m])) for m in range(len(heads))], dim=0)
            preds.append(pr_m.mean(dim=0).cpu())
    return torch.cat(preds, dim=0), adapt_ms


def run_suite(title, protocol, folds, save_dir, pool):
    opt = Config("configs/params_riga.yaml")
    spliter = RigaPlusSpliter(opt, target="cup", rater_indices=[0, 1, 2, 3, 4, 5], protocol=protocol, val_ratio=0.15)

    pers_unif = ConvexPhysicsPersonalizer(mode="platt_uniform", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV)
    pers_b0 = ConvexPhysicsPersonalizer(mode="b0_roi", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV)
    pers_ph4 = ConvexPhysicsPersonalizer(mode="physics4", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV)

    seen_agg = {m: {"d": [], "deach": [], "h": [], "n2": [], "ece": []} for m in ["0-shot Ensemble", "B0_ROI", "Physics4"]}
    methods_u = ["Uniform-Platt", "CM-Global-FT", "Ens-Head-FT", "B0_ROI", "Physics4"]
    unseen_agg = {
        k: {m: {"ep_d": [], "ep_h": [], "ep_n2": [], "ece": [], "uece": [], "bri": [], "ms": [], "case_d": []} for m in methods_u}
        for k in K_LIST
    }
    cons_u_d, cons_u_h, cons_u_n2, cons_u_ece, cons_u_uece = [], [], [], [], []
    diag_lines = []

    for f in folds:
        ckpt_list = [train_member(f, m, save_dir, protocol, opt, spliter) for m in range(M_MEMBERS)]
        members = []
        for cp in ckpt_list:
            mem = EnsembleUnetMember(input_channels=3).cuda()
            mem.load_state_dict(safe_torch_load(cp, map_location="cpu")["model"])
            mem.eval()
            members.append(mem)

        _, _, test_loader = spliter.get_datasets(fold_idx=f)
        sub_idx = spliter.splits[f]["subtrain_index"]
        tgt_idx = sub_idx if protocol == "kfold" else spliter.splits[f]["target_support_index"]

        sub_cache = precompute_ensemble_cache(members, spliter.dataset, indices=sub_idx)
        tgt_cache = sub_cache if protocol == "kfold" else precompute_ensemble_cache(members, spliter.dataset, indices=tgt_idx)
        tst_cache = precompute_ensemble_cache(members, spliter.dataset, loader=test_loader)

        # Build backbone-agnostic bases via ConvexPhysicsPersonalizer cleanly
        sup_b_ph4 = pers_ph4.build_bases(tgt_cache["imgs"].cuda(), tgt_cache["p_mean"].cuda(), tgt_cache["u_map"].cuda())
        sup_b_unif = pers_unif.build_bases(tgt_cache["imgs"].cuda(), tgt_cache["p_mean"].cuda(), tgt_cache["u_map"].cuda())
        tst_b_ph4 = pers_ph4.build_bases(tst_cache["imgs"].cuda(), tst_cache["p_mean"].cuda(), tst_cache["u_map"].cuda())

        sub_b_ph4 = sup_b_ph4 if protocol == "kfold" else pers_ph4.build_bases(sub_cache["imgs"].cuda(), sub_cache["p_mean"].cuda(), sub_cache["u_map"].cuda())
        sub_y_seen = sub_cache["masks"][:, :4].permute(1, 0, 2, 3).contiguous().cuda()
        tst_gts_seen = tst_cache["masks"][:, :4]
        tst_roi = tst_b_ph4["roi_bin"].cpu()
        tst_umap = tst_cache["u_map"]
        _diag = f"  [Diag F{f}] p_mean min={float(tst_cache['p_mean'].min().item()):.6f} max={float(tst_cache['p_mean'].max().item()):.4f} | roi_bin_frac={float(tst_roi.mean().item()):.4f} | u_map max={float(tst_umap.max().item()):.4f}"
        print(_diag, flush=True)
        diag_lines.append(_diag)

        # Seen [R1..R4]
        p0_s = tst_cache["p_mean"].expand(-1, 4, -1, -1)
        for mname, pr in [
            ("0-shot Ensemble", p0_s),
            ("B0_ROI", torch.sigmoid(torch.einsum("rd,ndhw->nrhw", pers_b0.solve_chunked(sub_b_ph4["phi"][:, :2], sub_b_ph4["w_hat"], sub_y_seen), tst_b_ph4["phi"][:, :2])).cpu()),
            ("Physics4", torch.sigmoid(torch.einsum("rd,ndhw->nrhw", pers_ph4.solve_chunked(sub_b_ph4["phi"], sub_b_ph4["w_hat"], sub_y_seen), tst_b_ph4["phi"])).cpu()),
        ]:
            dm = compute_dice_per_case(pr, tst_gts_seen)
            hm, _, n2m = compute_surface_metrics_parallel(pr, tst_gts_seen, pool)
            ece, _ = compute_roi_ece_and_brier(pr, tst_gts_seen, tst_roi)
            seen_agg[mname]["d"].append(dm.mean(axis=1))
            seen_agg[mname]["deach"].append(dm.mean(axis=0))
            seen_agg[mname]["h"].append(hm.mean(axis=1))
            seen_agg[mname]["n2"].append(n2m.mean(axis=1))
            seen_agg[mname]["ece"].append(ece)

        # Unseen [R5, R6]
        tst_gts_u = tst_cache["masks"][:, (4, 5)]
        p0_u = tst_cache["p_mean"].expand(-1, 2, -1, -1)
        d0 = compute_dice_per_case(p0_u, tst_gts_u).mean(axis=1)
        h0, _, n2_0 = compute_surface_metrics_parallel(p0_u, tst_gts_u, pool)
        e0, _ = compute_roi_ece_and_brier(p0_u, tst_gts_u, tst_roi)
        ue0 = compute_uncertain_ece(p0_u, tst_gts_u, tst_umap)
        cons_u_d.append(d0); cons_u_h.append(h0.mean(axis=1)); cons_u_n2.append(n2_0.mean(axis=1)); cons_u_ece.append(e0); cons_u_uece.append(ue0)

        sup_phi4 = sup_b_ph4["phi"]
        sup_wh = sup_b_ph4["w_hat"]
        sup_wu = sup_b_unif["w_hat"]
        sup_pm = tgt_cache["p_mean"].cuda()
        tst_pm = tst_cache["p_mean"].cuda()
        sup_msks_u = tgt_cache["masks"][:, (4, 5)].cuda()
        head_templates = [mem.head for mem in members]
        n_sup = sup_phi4.shape[0]

        def _rec(k_val, mname, pr, ms_val):
            cd = compute_dice_per_case(pr, tst_gts_u).mean(axis=1)
            ch, _, cn2 = compute_surface_metrics_parallel(pr, tst_gts_u, pool)
            ece, bri = compute_roi_ece_and_brier(pr, tst_gts_u, tst_roi)
            uece = compute_uncertain_ece(pr, tst_gts_u, tst_umap)
            s = unseen_agg[k_val][mname]
            s["ep_d"].append(float(cd.mean()))
            s["ep_h"].append(float(ch.mean()))
            s["ep_n2"].append(float(cn2.mean()))
            s["ece"].append(ece)
            s["uece"].append(uece)
            s["bri"].append(bri)
            s["ms"].append(ms_val)
            s["case_d"].append(cd)

        for k in K_LIST:
            ep_indices = [
                np.random.RandomState(opt.RANDOM_SEED + ep * 101 + f).choice(n_sup, size=k, replace=(n_sup < k)).tolist()
                for ep in range(N_EPISODES)
            ]
            ep_idx_t = torch.tensor(ep_indices, device="cuda", dtype=torch.long)
            idx_rep = ep_idx_t.repeat(2, 1)
            y_k = torch.cat([sup_msks_u[:, r][ep_idx_t] for r in range(2)], dim=0)

            for mname, pers_obj, phi_src, w_src in [
                ("Uniform-Platt", pers_unif, sup_phi4[:, :2], sup_wu),
                ("B0_ROI", pers_b0, sup_phi4[:, :2], sup_wh),
                ("Physics4", pers_ph4, sup_phi4, sup_wh),
            ]:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    th, _ = pers_obj.solve_newton_batched(phi_src[idx_rep], w_src[idx_rep], y_k)
                torch.cuda.synchronize()
                ms_r = ((time.perf_counter() - t0) * 1000.0) / (N_EPISODES * 2)
                th_re = th.reshape(2, N_EPISODES, phi_src.shape[1])
                tst_p = tst_b_ph4["phi"][:, : phi_src.shape[1]]
                for ep in range(N_EPISODES):
                    with torch.no_grad():
                        pr = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th_re[:, ep], tst_p)).cpu()
                    _rec(k, mname, pr, ms_r)

            for ep in range(N_EPISODES):
                c_idx = ep_indices[ep]
                pr_cm, ms_cm, pr_eh, ms_eh = [], [], [], []
                for r in range(2):
                    yr = sup_msks_u[c_idx, r]
                    p, m = run_cm_global_ft(sup_pm[c_idx], sup_wh[c_idx], yr, tst_pm)
                    pr_cm.append(p); ms_cm.append(m)
                    p, m = run_ensemble_head_ft(head_templates, tgt_cache["feats5"][c_idx], sup_wh[c_idx], yr, tst_cache["feats5"])
                    pr_eh.append(p); ms_eh.append(m)
                _rec(k, "CM-Global-FT", torch.cat(pr_cm, dim=1), float(np.mean(ms_cm)))
                _rec(k, "Ens-Head-FT", torch.cat(pr_eh, dim=1), float(np.mean(ms_eh)))

        del members, sub_cache, tgt_cache, tst_cache
        torch.cuda.empty_cache()
        print(f"Finished Deep Ensemble {title} fold {f}", flush=True)

    n_f = len(folds)
    def _fep(vals):
        return np.array(vals, dtype=np.float64).reshape(n_f, N_EPISODES).mean(axis=0)

    def _fcase(lst):
        return np.concatenate([np.mean(lst[fi * N_EPISODES : (fi + 1) * N_EPISODES], axis=0) for fi in range(n_f)])

    lines = ["\n" + "=" * 96, f"BACKBONE-AGNOSTIC PLUG-AND-PLAY (5x ResNet-34 Deep Ensemble): {title}", "=" * 96] + diag_lines
    lines.append("\n[Seen R1..R4 (Full Subtrain)]")
    for mname in ["0-shot Ensemble", "B0_ROI", "Physics4"]:
        s = seen_agg[mname]
        lines.append(
            f"  [{mname:<16}] Dice={np.concatenate(s['d']).mean()*100:.2f}% {np.round(np.mean(s['deach'],0)*100,2)} | "
            f"HD95={np.concatenate(s['h']).mean():.3f} | NSD@2={np.concatenate(s['n2']).mean()*100:.2f}% | ROI-ECE={np.mean(s['ece']):.4f}"
        )

    lines.append(
        f"\n[Unseen R5, R6 | 0-shot Ensemble]: Dice={np.concatenate(cons_u_d).mean()*100:.2f}% | "
        f"HD95={np.concatenate(cons_u_h).mean():.3f} | NSD@2={np.concatenate(cons_u_n2).mean()*100:.2f}% | "
        f"ROI-ECE={np.mean(cons_u_ece):.4f} | U-ECE={np.mean(cons_u_uece):.4f}"
    )

    comp = ["Uniform-Platt", "CM-Global-FT", "Ens-Head-FT", "B0_ROI"]
    raw_p = {t: [] for t in comp}
    st_store = {}
    for k in K_LIST:
        ph_cd = _fcase(unseen_agg[k]["Physics4"]["case_d"])
        st_store[k] = {}
        for t in comp:
            st = paired_stats_summary(ph_cd, _fcase(unseen_agg[k][t]["case_d"]))
            st_store[k][t] = st
            raw_p[t].append(st[3])
    holm_p = {t: holm_bonferroni(raw_p[t]) for t in comp}

    for ik, k in enumerate(K_LIST):
        lines.append(f"\n--- K = {k}-shot ---")
        for m in methods_u:
            ds = unseen_agg[k][m]
            ep_d = _fep(ds["ep_d"]); ep_h = _fep(ds["ep_h"]); ep_n2 = _fep(ds["ep_n2"])
            lines.append(
                f"  [{m:<15}] Dice={ep_d.mean()*100:.2f}±{ep_d.std()*100:.2f}% | HD95={ep_h.mean():.3f} | "
                f"NSD@2={ep_n2.mean()*100:.2f}% | ROI-ECE={np.mean(ds['ece']):.4f} | U-ECE={np.mean(ds['uece']):.4f} | "
                f"Brier={np.mean(ds['bri']):.4f} | Adapt={np.mean(ds['ms']):.1f}ms"
            )
        for t in comp:
            st = st_store[k][t]
            lines.append(
                f"  >> Physics4 vs {t:<14}: Δ={st[0]*100:+.2f}% 95%CI=[{st[1]*100:+.2f}%, {st[2]*100:+.2f}%] | "
                f"r={st[4]:+.3f} | p_holm={holm_p[t][ik]:.2e}"
            )
    return "\n".join(lines)


def main():
    t0 = time.time()
    n_workers = min(24, os.cpu_count() or 8)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        r_kf = run_suite("RIGA+ Cup 4-Fold CV", "kfold", [0, 1, 2, 3], "../models/RIGA_cup_DeepEnsemble", pool)
        r_cd = run_suite("RIGA+ Cup MESSIDOR 440 Blind", "cross_domain", [0], "../models/RIGA_cd_cup_DeepEnsemble", pool)

    rep = (
        "STAGE 2 BACKBONE-AGNOSTIC PLUG-AND-PLAY REPORT (5x Standard ResNet-34 U-Net Deep Ensemble)\n"
        "ZERO VAE, ZERO fcomb, ZERO DDC-Loss; priors zero-shot transferred (la=0.8, lb=0.2, lv=1.5)\n"
        + r_kf + "\n" + r_cd + f"\n\nElapsed: {time.time() - t0:.1f}s\n"
    )
    print(rep)
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(rep)
    print(f"Saved report to {OUT_REPORT}")




if __name__ == "__main__":
    main()