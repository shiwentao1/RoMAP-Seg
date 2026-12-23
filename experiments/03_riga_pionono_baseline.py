"""Experiment 03: Pionono (MICCAI'23) 4-Fold training and unbiased MAP/MLE unseen adaptation vs Physics4."""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from romap_seg.paths import REPORT_DIR, setup_runtime

setup_runtime(chdir_legacy=True)

from romap_seg.eval_core import (
    K_LIST,
    N_EPISODES,
    load_net,
    precompute_loader_cache,
)
from romap_seg.metrics import (
    compute_dice_per_case,
    compute_roi_ece_and_brier,
    compute_surface_metrics_parallel,
    compute_uncertain_ece,
    holm_bonferroni,
    paired_stats_summary,
)

import multiprocessing as mp
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset



from configs.config import Config
from dataloader.riga_dataset import RigaPlusSpliter, preprocess_riga_batch
from romap_seg.personalizer import ConvexPhysicsPersonalizer
from lib.initialize_optimization import GeneralizedDiceLoss
from lib.ucsp_modules import FairStage2Loss
from pionono_models.model_pionono import PiononoModel
from Probabilistic_Unet_Pytorch.utils import l2_regularisation
from utils.utils import rand_seed

OUT_REPORT = os.path.join(REPORT_DIR, "03_riga_pionono_baseline.txt")
SAVE_DIR = "../models/RIGA_cup_Pionono"
FOLDS = [0, 1, 2, 3]
EPOCHS = 80
LR = 1e-4
VAL_INTERVAL = 2
Z_PRIOR_SIGMA = 2.0
LOCKED_LA = 0.8
LOCKED_LB = 0.2
LOCKED_LV = 1.5


def build_pionono():
    m = PiononoModel(
        input_channels=3,
        num_classes=1,
        annotators=[0, 1, 2, 3],
        gold_annotators=[0],
        latent_dim=8,
        z_prior_mu=0.0,
        z_prior_sigma=Z_PRIOR_SIGMA,
        z_posterior_init_sigma=1.0,
        no_head_layers=3,
        head_kernelsize=1,
        head_dilation=1,
        kl_factor=1e-4,
        reg_factor=1e-5,
        mc_samples=4,
    )
    return m.cuda().float()


def train_pionono_fold(fold_idx, opt, spliter):
    os.makedirs(SAVE_DIR, exist_ok=True)
    ckpt_path = os.path.join(SAVE_DIR, f"Pionono_RIGA_{fold_idx}_best.pth")
    if os.path.exists(ckpt_path):
        print(f"Found existing Pionono checkpoint for fold {fold_idx}: {ckpt_path}", flush=True)
        return ckpt_path

    train_loader, val_loader, _ = spliter.get_datasets(fold_idx=fold_idx)
    rand_seed(opt.RANDOM_SEED + fold_idx)
    model = build_pionono()
    gdl_fn = GeneralizedDiceLoss(normalization="sigmoid")
    s2_loss_fn = FairStage2Loss(gdl_fn, mode="gdl_sdice")
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_val = -1.0
    for ep in range(EPOCHS):
        model.train()
        ep_loss = 0.0
        n_steps = 0
        for patch, masks, _ in train_loader:
            pt, mt = preprocess_riga_batch(patch, masks, training=True)
            pt_c = pt.cuda()
            mt_c = mt[:, :4].cuda()
            B = pt_c.shape[0]

            optimizer.zero_grad()
            model.forward(pt_c)
            logits_list = []
            kl_tot = 0.0
            for r in range(4):
                ann_r = torch.full((B,), r, device=pt_c.device, dtype=torch.long)
                lg_r, _ = model.mc_sampling(annotator=ann_r, use_softmax=False)
                logits_list.append(lg_r)
                kl_tot = kl_tot + model.z.get_kl_loss(ann_r)
            logits = torch.cat(logits_list, dim=1)  # (B, 4, H, W)
            seg_loss, _ = s2_loss_fn(logits, mt_c)
            reg_loss = l2_regularisation(model.head.layers) * model.reg_factor
            loss = seg_loss + model.kl_factor * (kl_tot / 4.0) + reg_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            # Keep LowerCholesky diagonal strictly positive
            with torch.no_grad():
                for a in range(model.z.posterior_covtril.shape[0]):
                    torch.diagonal(model.z.posterior_covtril[a]).clamp_(min=1e-3)

            ep_loss += float(loss.detach().item())
            n_steps += 1

        scheduler.step()

        if (ep + 1) % VAL_INTERVAL == 0 or (ep + 1) == EPOCHS:
            model.eval()
            val_dices = []
            with torch.no_grad():
                for patch, masks, _ in val_loader:
                    pt, mt = preprocess_riga_batch(patch, masks, training=False)
                    preds = torch.sigmoid(model.val_step(pt.cuda())).cpu()
                    d = compute_dice_per_case(preds, mt[:, :4]).mean()
                    val_dices.append(float(d))
            val_mean = float(np.mean(val_dices))
            if val_mean > best_val:
                best_val = val_mean
                torch.save(
                    {"epoch": ep + 1, "fold": fold_idx, "best_val_dice": best_val, "model": model.state_dict()},
                    ckpt_path,
                )
            if (ep + 1) % 20 == 0 or (ep + 1) == EPOCHS:
                print(
                    f"  [Pionono F{fold_idx} Ep {ep+1:03d}] Loss={ep_loss/max(n_steps,1):.4f} | "
                    f"ValDice={val_mean*100:.2f}% (Best={best_val*100:.2f}%)",
                    flush=True,
                )
    return ckpt_path


def adapt_pionono_unseen_map(model, sup_feats, sup_y, qry_feats, steps=50, lr=0.2, prior_coeff=1e-4):
    """Latent vector z_new optimization for an unseen rater given K support scans."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    z0 = model.z.posterior_mu.mean(dim=0, keepdim=True).detach().cuda()
    z_new = z0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z_new], lr=lr)
    K = sup_feats.shape[0]

    for _ in range(steps):
        opt.zero_grad()
        logits = model.head.forward(sup_feats, z_new.expand(K, -1), use_softmax=False).squeeze(1)
        bce = F.binary_cross_entropy_with_logits(logits, sup_y)
        probs = torch.sigmoid(logits)
        inter = (probs * sup_y).sum(dim=(-2, -1))
        sd = 1.0 - ((2.0 * inter + 1.0) / (probs.sum(dim=(-2, -1)) + sup_y.sum(dim=(-2, -1)) + 1.0)).mean()
        prior_reg = prior_coeff * ((z_new - z0) ** 2).sum() if prior_coeff > 0.0 else 0.0
        loss = 0.5 * bce + 0.5 * sd + prior_reg
        loss.backward()
        opt.step()

    torch.cuda.synchronize()
    adapt_ms = (time.perf_counter() - t0) * 1000.0

    preds = []
    with torch.no_grad():
        for i0 in range(0, qry_feats.shape[0], 32):
            i1 = min(i0 + 32, qry_feats.shape[0])
            qf = qry_feats[i0:i1]
            lg = model.head.forward(qf, z_new.expand(qf.shape[0], -1), use_softmax=False)
            preds.append(torch.sigmoid(lg).cpu())
    return torch.cat(preds, dim=0), adapt_ms


def main():
    t0 = time.time()
    opt = Config("configs/params_riga.yaml")
    spliter = RigaPlusSpliter(opt, target="cup", rater_indices=[0, 1, 2, 3, 4, 5], protocol="kfold", val_ratio=0.15)
    pers_ph4 = ConvexPhysicsPersonalizer(mode="physics4", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV)

    # 1. Train (or load) 4-fold Pionono on Seen [R1..R4]
    ckpt_paths = {}
    for f in FOLDS:
        print(f"=== Loading/Training Pionono Fold {f} (80 epochs, Seen R1..R4) ===", flush=True)
        ckpt_paths[f] = train_pionono_fold(f, opt, spliter)

    # 2. Evaluate Seen [R1..R4] & Unseen [R5, R6] under identical Fixed-Support Protocol
    seen_d, seen_deach, seen_h, seen_n2, seen_ece, seen_uece, seen_bri = [], [], [], [], [], [], []
    methods_u = ["Pionono-MAP", "Pionono-MLE", "Physics4"]
    unseen_agg = {
        k: {m: {"ep_d": [], "ep_h": [], "ep_n2": [], "ece": [], "uece": [], "bri": [], "ms": [], "case_d": []} for m in methods_u}
        for k in K_LIST
    }

    n_workers = min(24, os.cpu_count() or 8)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        for f in FOLDS:
            _, _, test_loader = spliter.get_datasets(fold_idx=f)
            sub_idx = spliter.splits[f]["subtrain_index"]
            sub_loader = DataLoader(Subset(spliter.dataset, sub_idx), batch_size=32, shuffle=False)

            s1_net = load_net(f"../models/RIGA_cup_S1_DDC/UCSPersona1_RIGA_{f}_best.pth", "ucsp_full", True)
            sub_cache = precompute_loader_cache(s1_net, sub_loader)
            tst_cache = precompute_loader_cache(s1_net, test_loader)
            del s1_net

            sup_b_ph4 = pers_ph4.build_bases(sub_cache["imgs"].cuda(), sub_cache["p_mean"].cuda(), sub_cache["u_map"].cuda())
            tst_b_ph4 = pers_ph4.build_bases(tst_cache["imgs"].cuda(), tst_cache["p_mean"].cuda(), tst_cache["u_map"].cuda())

            sub_imgs = sub_cache["imgs"]
            sub_msks = sub_cache["masks"]
            tst_imgs = tst_cache["imgs"]
            tst_gts_seen = tst_cache["masks"][:, :4]
            tst_gts_unseen = tst_cache["masks"][:, (4, 5)]
            tst_roi = tst_b_ph4["roi_bin"].cpu()
            tst_umap = tst_cache["u_map"]

            model = build_pionono()
            ck = torch.load(ckpt_paths[f], map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)

            # Seen [R1..R4]
            torch.manual_seed(opt.RANDOM_SEED + f)
            seen_p_l = []
            with torch.no_grad():
                for i0 in range(0, tst_imgs.shape[0], 32):
                    i1 = min(i0 + 32, tst_imgs.shape[0])
                    seen_p_l.append(torch.sigmoid(model.val_step(tst_imgs[i0:i1].cuda())).cpu())
            seen_p = torch.cat(seen_p_l, dim=0)
            dm = compute_dice_per_case(seen_p, tst_gts_seen)
            hm, _, n2m = compute_surface_metrics_parallel(seen_p, tst_gts_seen, pool)
            ece, bri = compute_roi_ece_and_brier(seen_p, tst_gts_seen, tst_roi)
            uece = compute_uncertain_ece(seen_p, tst_gts_seen, tst_umap)
            seen_d.append(dm.mean(axis=1))
            seen_deach.append(dm.mean(axis=0))
            seen_h.append(hm.mean(axis=1))
            seen_n2.append(n2m.mean(axis=1))
            seen_ece.append(ece)
            seen_uece.append(uece)
            seen_bri.append(bri)

            # Extract UNet features for Unseen Pionono optimization
            with torch.no_grad():
                sup_feats = torch.cat([model.unet.forward(sub_imgs[i0:i0+32].cuda()) for i0 in range(0, sub_imgs.shape[0], 32)], dim=0)
                tst_feats = torch.cat([model.unet.forward(tst_imgs[i0:i0+32].cuda()) for i0 in range(0, tst_imgs.shape[0], 32)], dim=0)
            sup_y_unseen = sub_msks[:, (4, 5)].cuda()
            sup_phi4 = sup_b_ph4["phi"]
            sup_wh = sup_b_ph4["w_hat"]
            tst_phi4 = tst_b_ph4["phi"]
            n_sup = sub_imgs.shape[0]

            def _rec(k_val, mname, pr_u, ms_val):
                cd = compute_dice_per_case(pr_u, tst_gts_unseen).mean(axis=1)
                ch, _, cn2 = compute_surface_metrics_parallel(pr_u, tst_gts_unseen, pool)
                u_ece, u_bri = compute_roi_ece_and_brier(pr_u, tst_gts_unseen, tst_roi)
                u_uece = compute_uncertain_ece(pr_u, tst_gts_unseen, tst_umap)
                slot = unseen_agg[k_val][mname]
                slot["ep_d"].append(float(cd.mean()))
                slot["ep_h"].append(float(ch.mean()))
                slot["ep_n2"].append(float(cn2.mean()))
                slot["ece"].append(u_ece)
                slot["uece"].append(u_uece)
                slot["bri"].append(u_bri)
                slot["ms"].append(ms_val)
                slot["case_d"].append(cd)

            for k in K_LIST:
                ep_indices = [
                    np.random.RandomState(opt.RANDOM_SEED + ep * 101 + f).choice(n_sup, size=k, replace=(n_sup < k)).tolist()
                    for ep in range(N_EPISODES)
                ]
                ep_idx_t = torch.tensor(ep_indices, device="cuda", dtype=torch.long)
                idx_rep = ep_idx_t.repeat(2, 1)
                y_k = torch.cat([sup_y_unseen[:, r][ep_idx_t] for r in range(2)], dim=0)

                torch.cuda.synchronize()
                t_ph = time.perf_counter()
                with torch.no_grad():
                    th_ph, _ = pers_ph4.solve_newton_batched(sup_phi4[idx_rep], sup_wh[idx_rep], y_k)
                torch.cuda.synchronize()
                ms_ph = ((time.perf_counter() - t_ph) * 1000.0) / (N_EPISODES * 2)
                th_ph_re = th_ph.reshape(2, N_EPISODES, sup_phi4.shape[1])

                for ep in range(N_EPISODES):
                    c_idx = ep_indices[ep]
                    with torch.no_grad():
                        pr_ph = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th_ph_re[:, ep], tst_phi4)).cpu()
                    _rec(k, "Physics4", pr_ph, ms_ph)

                    for mname, prior_c in [("Pionono-MAP", 1e-4), ("Pionono-MLE", 0.0)]:
                        pr_r_list, ms_list = [], []
                        for r in range(2):
                            pr_r, ms_r = adapt_pionono_unseen_map(
                                model, sup_feats[c_idx], sup_y_unseen[c_idx, r], tst_feats,
                                steps=50, lr=0.2, prior_coeff=prior_c,
                            )
                            pr_r_list.append(pr_r)
                            ms_list.append(ms_r)
                        _rec(k, mname, torch.cat(pr_r_list, dim=1), float(np.mean(ms_list)))

            del model, sub_cache, tst_cache, sup_feats, tst_feats
            torch.cuda.empty_cache()
            print(f"Evaluated Pionono fold {f}", flush=True)

    n_f = len(FOLDS)

    def _fep(vals):
        return np.array(vals, dtype=np.float64).reshape(n_f, N_EPISODES).mean(axis=0)

    def _fcase(lst):
        return np.concatenate([np.mean(lst[fi * N_EPISODES : (fi + 1) * N_EPISODES], axis=0) for fi in range(n_f)])

    comp = ["Pionono-MAP", "Pionono-MLE"]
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

    lines = [
        "STAGE 1 PIONONO (MICCAI'23) BENCHMARK REPORT [RIGA+ Cup 4-Fold CV]",
        f"Training: 80 epochs, lr={LR}, FairStage2Loss(gdl_sdice), Seen [R1..R4]",
        "Unseen adaptation: Adam lr=0.2, 50 steps from z0=mean(posterior_mu_seen); Physics4 paired on identical episodes\n",
        "[Seen R1..R4]",
        f"  [Pionono (MICCAI'23)] Dice={np.concatenate(seen_d).mean()*100:.2f}% {np.round(np.mean(seen_deach, 0)*100, 2)} | "
        f"HD95={np.concatenate(seen_h).mean():.3f} | NSD@2={np.concatenate(seen_n2).mean()*100:.2f}% | "
        f"ROI-ECE={np.mean(seen_ece):.4f} | U-ECE={np.mean(seen_uece):.4f} | Brier={np.mean(seen_bri):.4f}",
        "\n[Unseen R5, R6 (Fixed Support, 20 Episodes, Paired Comparison vs Physics4)]",
    ]
    for ik, k in enumerate(K_LIST):
        lines.append(f"\n--- K = {k}-shot ---")
        for m in methods_u:
            s = unseen_agg[k][m]
            ep_d = _fep(s["ep_d"])
            ep_h = _fep(s["ep_h"])
            ep_n2 = _fep(s["ep_n2"])
            lines.append(
                f"  [{m:<13}] Dice={ep_d.mean()*100:.2f}±{ep_d.std()*100:.2f}% | "
                f"HD95={ep_h.mean():.3f} | NSD@2={ep_n2.mean()*100:.2f}% | "
                f"ROI-ECE={np.mean(s['ece']):.4f} | U-ECE={np.mean(s['uece']):.4f} | "
                f"Brier={np.mean(s['bri']):.4f} | Adapt={np.mean(s['ms']):.1f}ms"
            )
        for t in comp:
            st = st_store[k][t]
            lines.append(
                f"  >> Physics4 vs {t:<11}: Δ={st[0]*100:+.2f}% 95%CI=[{st[1]*100:+.2f}%, {st[2]*100:+.2f}%] | "
                f"r={st[4]:+.3f} | p_holm={holm_p[t][ik]:.2e}"
            )
    lines.append(f"\nElapsed: {time.time() - t0:.1f}s\n")
    rep = "\n".join(lines)
    print(rep)
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(rep)
    print(f"Saved report to {OUT_REPORT}")


if __name__ == "__main__":
    main()