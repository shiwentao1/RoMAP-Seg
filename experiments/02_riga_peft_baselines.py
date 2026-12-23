"""Experiment 02: External few-shot baselines (Uniform-Platt, CM-Global, BitFit, LoRA r=4) vs RoMAP Physics4."""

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
    _make_uniform_w,
    load_net,
    precompute_indices_cache,
    precompute_loader_cache,
    run_fcomb_fewshot_ft,
)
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
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F



from configs.config import Config
from dataloader.riga_dataset import RigaPlusSpliter
from romap_seg.personalizer import ConvexPhysicsPersonalizer

OUT_REPORT = os.path.join(REPORT_DIR, "02_riga_peft_baselines.txt")
LOCKED_LA = 0.8
LOCKED_LB = 0.2
LOCKED_LV = 1.5


def run_cm_global_ft(sup_p_mean, sup_w_hat, sup_y, qry_p_mean, steps=40, lr=0.1, reg_w=0.05):
    """
    Global 2x2 Annotator Confusion Matrix adaptation (Tanno et al. CVPR'19):
      p_hat_r = t11 * p_mean + t01 * (1 - p_mean),
      t11 = sigmoid(a1), t01 = 1 - sigmoid(a0), initialized near identity (a0=a1=3.0).
    """
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    a0 = torch.tensor(3.0, device="cuda", requires_grad=True)
    a1 = torch.tensor(3.0, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([a0, a1], lr=lr)
    wf = sup_w_hat.squeeze(1)
    pm = sup_p_mean.squeeze(1)

    for _ in range(steps):
        opt.zero_grad()
        t11 = torch.sigmoid(a1)
        t01 = 1.0 - torch.sigmoid(a0)
        p_hat = (t11 * pm + t01 * (1.0 - pm)).clamp(1e-5, 1.0 - 1e-5)
        bce = -(sup_y * torch.log(p_hat) + (1.0 - sup_y) * torch.log(1.0 - p_hat))
        reg = reg_w * ((a0 - 3.0) ** 2 + (a1 - 3.0) ** 2)
        loss = (wf * bce).sum(dim=(-2, -1)).mean() + reg
        loss.backward()
        opt.step()

    torch.cuda.synchronize()
    adapt_ms = (time.perf_counter() - t0) * 1000.0

    with torch.no_grad():
        t11 = torch.sigmoid(a1)
        t01 = 1.0 - torch.sigmoid(a0)
        pr = (t11 * qry_p_mean + t01 * (1.0 - qry_p_mean)).clamp(0.0, 1.0).cpu()
    return pr, adapt_ms


def run_fcomb_bitfit_ft(fcomb_template, sup_feats, sup_mu, sup_w_hat, sup_y, qry_feats, qry_mu, steps=25, lr=2e-3, l2_w=0.02):
    """BitFit (Zaken et al. ACL'22): freeze all Conv weights in fcomb, adapt bias vectors only (49 params)."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fcomb = copy.deepcopy(fcomb_template).cuda()
    fcomb.eval()
    params = []
    for name, p in fcomb.named_parameters():
        if name.endswith("bias"):
            p.requires_grad_(True)
            params.append(p)
        else:
            p.requires_grad_(False)
    orig_params = [p.detach().clone() for p in params]
    opt = torch.optim.Adam(params, lr=lr)

    _, _, H, W = sup_feats.shape
    z_sup = sup_mu.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
    sup_in = torch.cat([sup_feats, z_sup], dim=1)
    wf = sup_w_hat.squeeze(1)

    for _ in range(steps):
        opt.zero_grad()
        logits = fcomb.last_layer(fcomb.layers(sup_in)).squeeze(1)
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


class LoRAConv1x1(nn.Module):
    """Rank-r LoRA adapter wrapping a frozen 1x1 Conv2d (Hu et al. ICLR'22)."""

    def __init__(self, base_conv, rank=4, alpha=4.0):
        super().__init__()
        self.base_conv = base_conv
        for p in self.base_conv.parameters():
            p.requires_grad_(False)
        in_c = base_conv.in_channels
        out_c = base_conv.out_channels
        self.scale = float(alpha) / float(rank)
        self.lora_a = nn.Parameter(torch.empty(rank, in_c))
        self.lora_b = nn.Parameter(torch.zeros(out_c, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=np.sqrt(5.0))

    def forward(self, x):
        out = self.base_conv(x)
        delta_w = (self.lora_b @ self.lora_a).view(self.base_conv.out_channels, self.base_conv.in_channels, 1, 1)
        return out + self.scale * F.conv2d(x, delta_w)


def run_fcomb_lora_ft(fcomb_template, sup_feats, sup_mu, sup_w_hat, sup_y, qry_feats, qry_mu, rank=4, steps=25, lr=2e-3, l2_w=0.02):
    """LoRA-FT (rank-4 adapters on fcomb.layers 1x1 convs + last_layer.bias)."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fcomb = copy.deepcopy(fcomb_template).cuda()
    fcomb.eval()
    for p in fcomb.parameters():
        p.requires_grad_(False)

    new_layers = []
    lora_params = []
    for m in fcomb.layers:
        if isinstance(m, nn.Conv2d):
            wm = LoRAConv1x1(m, rank=rank, alpha=float(rank)).cuda()
            lora_params.extend([wm.lora_a, wm.lora_b])
            new_layers.append(wm)
        else:
            new_layers.append(m)
    fcomb.layers = nn.Sequential(*new_layers)

    bias_p = fcomb.last_layer.bias
    bias_p.requires_grad_(True)
    orig_bias = bias_p.detach().clone()
    opt = torch.optim.Adam(lora_params + [bias_p], lr=lr)

    _, _, H, W = sup_feats.shape
    z_sup = sup_mu.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
    sup_in = torch.cat([sup_feats, z_sup], dim=1)
    wf = sup_w_hat.squeeze(1)

    for _ in range(steps):
        opt.zero_grad()
        logits = fcomb.last_layer(fcomb.layers(sup_in)).squeeze(1)
        bce = (wf * (F.softplus(logits) - sup_y * logits)).sum(dim=(-2, -1)).mean()
        probs = torch.sigmoid(logits)
        inter = (probs * sup_y).sum(dim=(-2, -1))
        sd = 1.0 - ((2.0 * inter + 1.0) / (probs.sum(dim=(-2, -1)) + sup_y.sum(dim=(-2, -1)) + 1.0)).mean()
        l2 = sum((p ** 2).sum() for p in lora_params) + ((bias_p - orig_bias) ** 2).sum()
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


def run_benchmark(title, protocol, folds, s1_dir, target_raters, pool):
    opt = Config("configs/params_riga.yaml")
    spliter = RigaPlusSpliter(opt, target="cup", rater_indices=[0, 1, 2, 3, 4, 5], protocol=protocol, val_ratio=0.15)
    methods = [
        "Uniform-Platt",
        "CM-Global-FT",
        "BitFit-FT",
        "LoRA-FT (r=4)",
        "Fcomb-Full-FT",
        "B0_ROI",
        "Physics4",
    ]
    agg = {
        k: {m: {"ep_d": [], "ep_h": [], "ep_nsd2": [], "ece": [], "uece": [], "bri": [], "ms": [], "case_d": []} for m in methods}
        for k in K_LIST
    }

    pers_unif = ConvexPhysicsPersonalizer(mode="platt_uniform", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV)
    pers_b0 = ConvexPhysicsPersonalizer(mode="b0_roi", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV)
    pers_ph4 = ConvexPhysicsPersonalizer(mode="physics4", lam_a=LOCKED_LA, lam_b=LOCKED_LB, lam_v=LOCKED_LV)

    for f in folds:
        _, _, test_loader = spliter.get_datasets(fold_idx=f)
        cand_idx = spliter.splits[f]["subtrain_index"] if protocol == "kfold" else spliter.splits[f]["target_support_index"]
        s1_net = load_net(os.path.join(s1_dir, f"UCSPersona1_RIGA_{f}_best.pth"), "ucsp_full", True)
        sup_cache = precompute_indices_cache(s1_net, spliter.dataset, cand_idx)
        tst_cache = precompute_loader_cache(s1_net, test_loader)

        sup_phi = sup_cache["phi11"].cuda()
        sup_wh = sup_cache["w_hat"].cuda()
        sup_wu = _make_uniform_w(sup_wh)
        sup_pm = sup_cache["p_mean"].cuda()
        sup_msks = sup_cache["masks"][:, target_raters].cuda()
        sup_feats = sup_cache["feats"].cuda()
        sup_mu = sup_cache["mu"].cuda()

        tst_phi = tst_cache["phi11"].cuda()
        tst_pm = tst_cache["p_mean"].cuda()
        tst_gts = tst_cache["masks"][:, target_raters]
        tst_roi = tst_cache["roi_bin"]
        tst_umap = tst_cache["u_map"]
        tst_feats = tst_cache["feats"].cuda()
        tst_mu = tst_cache["mu"].cuda()

        n_sup = sup_phi.shape[0]
        n_rat = len(target_raters)

        def _rec(k_val, mname, probs, ms_val):
            cd = compute_dice_per_case(probs, tst_gts).mean(axis=1)
            ch, _, cn2 = compute_surface_metrics_parallel(probs, tst_gts, pool)
            ece, bri = compute_roi_ece_and_brier(probs, tst_gts, tst_roi)
            uece = compute_uncertain_ece(probs, tst_gts, tst_umap)
            s = agg[k_val][mname]
            s["ep_d"].append(float(cd.mean()))
            s["ep_h"].append(float(ch.mean()))
            s["ep_nsd2"].append(float(cn2.mean()))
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
            idx_rep = ep_idx_t.repeat(n_rat, 1)
            y_k = torch.cat([sup_msks[:, r][ep_idx_t] for r in range(n_rat)], dim=0)

            # 1-3. Convex MAP family using ConvexPhysicsPersonalizer
            for mname, pers_obj, ch_idx, use_unif in [
                ("Uniform-Platt", pers_unif, [0, 1], True),
                ("B0_ROI", pers_b0, [0, 1], False),
                ("Physics4", pers_ph4, [0, 1, 8, 9], False),
            ]:
                w_use = sup_wu if use_unif else sup_wh
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    th, _ = pers_obj.solve_newton_batched(sup_phi[:, ch_idx][idx_rep], w_use[idx_rep], y_k)
                torch.cuda.synchronize()
                ms_r = ((time.perf_counter() - t0) * 1000.0) / (N_EPISODES * n_rat)
                th_re = th.reshape(n_rat, N_EPISODES, len(ch_idx))
                for ep in range(N_EPISODES):
                    with torch.no_grad():
                        pr = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th_re[:, ep], tst_phi[:, ch_idx])).cpu()
                    _rec(k, mname, pr, ms_r)

            # 4-7. Per-episode gradient/CM baselines
            for ep in range(N_EPISODES):
                c_idx = ep_indices[ep]
                # CM-Global-FT
                pr_cm, ms_cm = [], []
                pr_bf, ms_bf = [], []
                pr_lo, ms_lo = [], []
                pr_fu, ms_fu = [], []
                for r in range(n_rat):
                    y_r = sup_msks[c_idx, r]
                    p, m = run_cm_global_ft(sup_pm[c_idx], sup_wh[c_idx], y_r, tst_pm)
                    pr_cm.append(p); ms_cm.append(m)
                    p, m = run_fcomb_bitfit_ft(s1_net.fcomb, sup_feats[c_idx], sup_mu[c_idx], sup_wh[c_idx], y_r, tst_feats, tst_mu)
                    pr_bf.append(p); ms_bf.append(m)
                    p, m = run_fcomb_lora_ft(s1_net.fcomb, sup_feats[c_idx], sup_mu[c_idx], sup_wh[c_idx], y_r, tst_feats, tst_mu)
                    pr_lo.append(p); ms_lo.append(m)
                    p, m = run_fcomb_fewshot_ft(s1_net.fcomb, sup_feats[c_idx], sup_mu[c_idx], sup_wh[c_idx], y_r, tst_feats, tst_mu)
                    pr_fu.append(p); ms_fu.append(m)

                _rec(k, "CM-Global-FT", torch.cat(pr_cm, dim=1), float(np.mean(ms_cm)))
                _rec(k, "BitFit-FT", torch.cat(pr_bf, dim=1), float(np.mean(ms_bf)))
                _rec(k, "LoRA-FT (r=4)", torch.cat(pr_lo, dim=1), float(np.mean(ms_lo)))
                _rec(k, "Fcomb-Full-FT", torch.cat(pr_fu, dim=1), float(np.mean(ms_fu)))

        del s1_net
        print(f"Finished PEFT baselines {title} fold {f}", flush=True)

    n_f = len(folds)
    def _fep(vals):
        return np.array(vals, dtype=np.float64).reshape(n_f, N_EPISODES).mean(axis=0)

    def _fcase(lst):
        return np.concatenate([np.mean(lst[fi * N_EPISODES : (fi + 1) * N_EPISODES], axis=0) for fi in range(n_f)])

    rater_tag = [f"R{r + 1}" for r in target_raters]
    lines = ["\n" + "=" * 98, f"EXTERNAL FEW-SHOT BASELINES: {title} (Unseen {rater_tag})", "=" * 98]

    comp_targets = ["Uniform-Platt", "CM-Global-FT", "BitFit-FT", "LoRA-FT (r=4)"]
    raw_p = {t: [] for t in comp_targets}
    st_store = {}
    for k in K_LIST:
        ph_cd = _fcase(agg[k]["Physics4"]["case_d"])
        st_store[k] = {}
        for t in comp_targets:
            st = paired_stats_summary(ph_cd, _fcase(agg[k][t]["case_d"]))
            st_store[k][t] = st
            raw_p[t].append(st[3])
    holm_p = {t: holm_bonferroni(raw_p[t]) for t in comp_targets}

    for ik, k in enumerate(K_LIST):
        lines.append(f"\n--- K = {k}-shot ---")
        for m in methods:
            ds = agg[k][m]
            ep_d = _fep(ds["ep_d"])
            ep_h = _fep(ds["ep_h"])
            ep_n2 = _fep(ds["ep_nsd2"])
            lines.append(
                f"  [{m:<15}] Dice={ep_d.mean()*100:.2f}±{ep_d.std()*100:.2f}% | "
                f"HD95={ep_h.mean():.3f} | NSD@2={ep_n2.mean()*100:.2f}% | "
                f"ROI-ECE={np.mean(ds['ece']):.4f} | U-ECE={np.mean(ds['uece']):.4f} | "
                f"Brier={np.mean(ds['bri']):.4f} | Adapt={np.mean(ds['ms']):.1f}ms"
            )
        for t in comp_targets:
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
        r1 = run_benchmark("RIGA+ Cup 4-Fold CV", "kfold", [0, 1, 2, 3], "../models/RIGA_cup_S1_DDC", (4, 5), pool)
        r2 = run_benchmark("RIGA+ Cup MESSIDOR 440 Blind", "cross_domain", [0], "../models/RIGA_cd_cup_S1_DDC", (4, 5), pool)
        r3 = run_benchmark("RIGA+ Cup Rotated-R3 Holdout", "kfold", [0, 1, 2, 3], "../models/RIGA_cup_rotR3_S1_DDC", (2, 5), pool)

    full = (
        "STAGE 1 EXTERNAL FEW-SHOT BASELINES REPORT\n"
        "Methods: Uniform-Platt (2p), CM-Global-FT (Tanno CVPR'19, 2p), BitFit-FT (Zaken ACL'22, 49p), "
        "LoRA-FT r=4 (Hu ICLR'22, 409p), Fcomb-Full-FT (~1.2Kp), B0_ROI (2p), Physics4 (4p)\n"
        + r1 + "\n" + r2 + "\n" + r3 + f"\n\nElapsed: {time.time() - t0:.1f}s\n"
    )
    print(full)
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(full)
    print(f"Saved report to {OUT_REPORT}")


if __name__ == "__main__":
    main()