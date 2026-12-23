"""Experiment 09: Cross-rater 6x6 swap personalization audit (Physics4 vs Fcomb-FT, Pionono-MLE, Ens-Head-FT)."""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from romap_seg.paths import REPORT_DIR, setup_runtime

setup_runtime(chdir_legacy=True)

from romap_seg.baselines import (
    EnsembleUnetMember,
    adapt_pionono_unseen_map,
    build_pionono,
    precompute_ensemble_cache,
    run_ensemble_head_ft,
)
from romap_seg.eval_core import (
    N_EPISODES,
    load_net,
    precompute_loader_cache,
    run_fcomb_fewshot_ft,
)

import copy
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset



from configs.config import Config
from dataloader.riga_dataset import RigaPlusSpliter
from romap_seg.personalizer import ConvexPhysicsPersonalizer, safe_torch_load

OUT_REPORT = os.path.join(REPORT_DIR, "09_personalization_swap_audit.txt")
FOLDS = [0, 1, 2, 3]
KS = [1, 5]
METHODS = ["Physics4", "Fcomb-Full-FT", "Pionono-MLE", "Ens-Head-FT"]
R_NAMES = ["R1", "R2", "R3", "R4", "R5", "R6"]


@torch.no_grad()
def dice_row_gpu(prob_1, gts_6, thresh=0.5):
    """prob_1: (N, 1, H, W) CUDA, gts_6: (N, 6, H, W) CUDA -> np.ndarray (6,) mean binary Dice."""
    pb = (prob_1 > thresh).float()
    gb = (gts_6 > 0.5).float()
    inter = (pb * gb).sum(dim=(-2, -1))
    denom = pb.sum(dim=(-2, -1)) + gb.sum(dim=(-2, -1))
    d = torch.where(denom > 0, (2.0 * inter) / denom.clamp(min=1e-8), torch.ones_like(denom))
    return d.mean(dim=0).cpu().numpy().astype(np.float64)


def fit_eval_fcomb_full(fcomb_template, sup_feats, sup_mu, sup_w_hat, sup_y, qry_feats, qry_mu, gts_6,
                        steps=100, bs=32, lr=2e-3, l2_w=0.02, seed=1337):
    fcomb = copy.deepcopy(fcomb_template).cuda()
    fcomb.train()
    orig = [p.detach().clone() for p in fcomb.parameters()]
    params = list(fcomb.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.RandomState(seed)
    N, _, H, W = sup_feats.shape
    wf_all = sup_w_hat.squeeze(1)

    for _ in range(steps):
        bi = rng.choice(N, size=min(bs, N), replace=False)
        bi_t = torch.from_numpy(bi).to(sup_feats.device)
        zf = sup_mu[bi_t].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
        inp = torch.cat([sup_feats[bi_t], zf], dim=1)
        yb = sup_y[bi_t]
        wf = wf_all[bi_t]
        opt.zero_grad()
        logits = fcomb.last_layer(fcomb.layers(inp)).squeeze(1)
        bce = (wf * (F.softplus(logits) - yb * logits)).sum(dim=(-2, -1)).mean()
        probs = torch.sigmoid(logits)
        inter = (probs * yb).sum(dim=(-2, -1))
        sd = 1.0 - ((2.0 * inter + 1.0) / (probs.sum(dim=(-2, -1)) + yb.sum(dim=(-2, -1)) + 1.0)).mean()
        l2 = sum(((p - p0) ** 2).sum() for p, p0 in zip(params, orig))
        loss = 0.5 * bce + 0.5 * sd + l2_w * l2
        loss.backward()
        opt.step()

    fcomb.eval()
    preds = []
    with torch.no_grad():
        for i0 in range(0, qry_feats.shape[0], 32):
            i1 = min(i0 + 32, qry_feats.shape[0])
            zq = qry_mu[i0:i1].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
            qin = torch.cat([qry_feats[i0:i1], zq], dim=1)
            preds.append(torch.sigmoid(fcomb.last_layer(fcomb.layers(qin))))
    pr = torch.cat(preds, dim=0)
    assert not torch.isnan(pr).any(), "NaN in Fcomb-Full-FT full"
    return dice_row_gpu(pr, gts_6)


def fit_eval_pionono_full(model, sup_feats, sup_y, qry_feats, gts_6,
                          steps=100, bs=32, lr=0.2, seed=1337):
    z0 = model.z.posterior_mu.mean(dim=0, keepdim=True).detach().cuda()
    z_new = z0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z_new], lr=lr)
    rng = np.random.RandomState(seed)
    N = sup_feats.shape[0]

    for _ in range(steps):
        bi = rng.choice(N, size=min(bs, N), replace=False)
        bi_t = torch.from_numpy(bi).to(sup_feats.device)
        sf = sup_feats[bi_t]
        sy = sup_y[bi_t]
        opt.zero_grad()
        logits = model.head.forward(sf, z_new.expand(sf.shape[0], -1), use_softmax=False).squeeze(1)
        bce = F.binary_cross_entropy_with_logits(logits, sy)
        probs = torch.sigmoid(logits)
        inter = (probs * sy).sum(dim=(-2, -1))
        sd = 1.0 - ((2.0 * inter + 1.0) / (probs.sum(dim=(-2, -1)) + sy.sum(dim=(-2, -1)) + 1.0)).mean()
        loss = 0.5 * bce + 0.5 * sd
        loss.backward()
        opt.step()

    preds = []
    with torch.no_grad():
        for i0 in range(0, qry_feats.shape[0], 32):
            i1 = min(i0 + 32, qry_feats.shape[0])
            qf = qry_feats[i0:i1]
            lg = model.head.forward(qf, z_new.expand(qf.shape[0], -1), use_softmax=False)
            preds.append(torch.sigmoid(lg))
    pr = torch.cat(preds, dim=0)
    assert not torch.isnan(pr).any(), "NaN in Pionono-MLE full"
    return dice_row_gpu(pr, gts_6)


def fit_eval_ens_head_full(head_templates, sup_feats5_cpu, sup_w_hat, sup_y, qry_feats5_cpu, gts_6,
                           steps=100, bs=32, lr=2e-2, l2_w=1e-3, seed=1337):
    heads = nn.ModuleList([copy.deepcopy(h).cuda() for h in head_templates])
    for p in heads.parameters():
        p.requires_grad_(True)
    orig = [p.detach().clone() for p in heads.parameters()]
    opt = torch.optim.Adam(heads.parameters(), lr=lr)
    rng = np.random.RandomState(seed)
    N = sup_feats5_cpu.shape[0]
    wf_all = sup_w_hat.squeeze(1)

    for _ in range(steps):
        bi = rng.choice(N, size=min(bs, N), replace=False)
        sf = sup_feats5_cpu[bi].cuda().float()
        bi_t = torch.from_numpy(bi).to(sup_y.device)
        wf = wf_all[bi_t]
        yb = sup_y[bi_t]
        opt.zero_grad()
        pr_m = torch.stack([torch.sigmoid(heads[m](sf[:, m]).squeeze(1)) for m in range(len(heads))], dim=0)
        p_ens = pr_m.mean(dim=0).clamp(1e-5, 1.0 - 1e-5)
        bce = -(yb * torch.log(p_ens) + (1.0 - yb) * torch.log(1.0 - p_ens))
        bce_l = (wf * bce).sum(dim=(-2, -1)).mean()
        inter = (p_ens * yb).sum(dim=(-2, -1))
        sd = 1.0 - ((2.0 * inter + 1.0) / (p_ens.sum(dim=(-2, -1)) + yb.sum(dim=(-2, -1)) + 1.0)).mean()
        l2 = sum(((p - p0) ** 2).sum() for p, p0 in zip(heads.parameters(), orig))
        loss = 0.5 * bce_l + 0.5 * sd + l2_w * l2
        loss.backward()
        opt.step()

    preds = []
    with torch.no_grad():
        for i0 in range(0, qry_feats5_cpu.shape[0], 32):
            i1 = min(i0 + 32, qry_feats5_cpu.shape[0])
            qf = qry_feats5_cpu[i0:i1].cuda().float()
            pr_m = torch.stack([torch.sigmoid(heads[m](qf[:, m])) for m in range(len(heads))], dim=0)
            preds.append(pr_m.mean(dim=0))
    pr = torch.cat(preds, dim=0)
    assert not torch.isnan(pr).any(), "NaN in Ens-Head-FT full"
    return dice_row_gpu(pr, gts_6)


def format_matrix_section(method, k_label, mat_list, pool_list):
    A = np.mean(mat_list, axis=0)
    pu = np.mean(pool_list, axis=0)
    fmt = lambda v: " ".join(f"{x * 100:6.2f}" for x in v)
    lines = [f"\n[{method} | K = {k_label}]", "          " + "  ".join(f"{r:>5}" for r in R_NAMES)]
    for a in range(6):
        lines.append(f"  th_{R_NAMES[a]}   " + fmt(A[a]))
    lines.append(f"  pool56  " + fmt(pu))
    for b in range(6):
        others = [A[a, b] for a in range(6) if a != b]
        other_ids = [a for a in range(6) if a != b]
        best_idx = other_ids[int(np.argmax(others))]
        best_o = max(others)
        lines.append(
            f"  [{R_NAMES[b]}] matched={A[b, b]*100:.2f} | best-other={best_o*100:.2f} ({R_NAMES[best_idx]}) | "
            f"pool56={pu[b]*100:.2f} | gap(matched-bestother)={(A[b, b]-best_o)*100:+.2f}"
        )
    def _swap(i, j):
        return 0.5 * ((A[i, i] - A[j, i]) + (A[j, j] - A[i, j])) * 100.0
    diag = np.diag(A)
    offdiag = (A.sum() - diag.sum()) / 30.0
    lines.append(
        f"  >> Δ_swap(R5,R6)={_swap(4,5):+.3f}% | Δ_swap(R3,R5)={_swap(2,4):+.3f}% | "
        f"Δ_swap(R3,R6)={_swap(2,5):+.3f}% | Δ_swap(R4,R5)={_swap(3,4):+.3f}% | "
        f"mean_diag-offdiag_all6={(diag.mean()-offdiag)*100:+.3f}%"
    )
    return "\n".join(lines)


def main():
    t0 = time.time()
    opt = Config("configs/params_riga.yaml")
    sp = RigaPlusSpliter(opt, target="cup", rater_indices=[0, 1, 2, 3, 4, 5], protocol="kfold", val_ratio=0.15)
    pers = ConvexPhysicsPersonalizer(mode="physics4", lam_a=0.8, lam_b=0.2, lam_v=1.5)

    stages = [1, 5, "Full"]
    M = {m: {k: [] for k in stages} for m in METHODS}
    P = {m: {k: [] for k in stages} for m in METHODS}
    GT_AGREE = []
    AREAS = []

    for f in FOLDS:
        tf0 = time.time()
        _, _, tl = sp.get_datasets(fold_idx=f)
        sub_idx = sp.splits[f]["subtrain_index"]
        sl = DataLoader(Subset(sp.dataset, sub_idx), batch_size=32, shuffle=False)
        n_sup = len(sub_idx)
        ep_map = {
            k: [
                np.random.RandomState(opt.RANDOM_SEED + e * 101 + f).choice(n_sup, size=k, replace=False).tolist()
                for e in range(N_EPISODES)
            ]
            for k in KS
        }

        # ================================================================
        # 1. Stage I UCSP backbone -> Physics4 + Fcomb-Full-FT
        # ================================================================
        net = load_net(f"../models/RIGA_cup_S1_DDC/UCSPersona1_RIGA_{f}_best.pth", "ucsp_full", True)
        sc = precompute_loader_cache(net, sl)
        tc = precompute_loader_cache(net, tl)
        fcomb_tmpl = copy.deepcopy(net.fcomb).cpu()
        del net

        sb = pers.build_bases(sc["imgs"].cuda(), sc["p_mean"].cuda(), sc["u_map"].cuda())
        tb = pers.build_bases(tc["imgs"].cuda(), tc["p_mean"].cuda(), tc["u_map"].cuda())
        sm_c = sc["masks"].cuda()
        tm_c = tc["masks"].cuda()
        phs, ws, pht = sb["phi"], sb["w_hat"], tb["phi"]
        D = phs.shape[1]

        AREAS.append(tm_c.sum(dim=(-2, -1)).mean(0).cpu().numpy())
        g = np.zeros((6, 6))
        for a in range(6):
            g[a] = dice_row_gpu(tm_c[:, a : a + 1], tm_c)
        GT_AGREE.append(g)

        # Physics4 K=1, 5
        for k in KS:
            idx = torch.tensor(ep_map[k], device="cuda")
            E = idx.shape[0]
            y = torch.cat([sm_c[:, r][idx] for r in range(6)], dim=0)
            ir = idx.repeat(6, 1)
            with torch.no_grad():
                th, _ = pers.solve_newton_batched(phs[ir], ws[ir], y)
                th = th.reshape(6, E, D)
                ip = torch.cat([idx, idx], dim=1)
                yp = torch.cat([sm_c[:, 4][idx], sm_c[:, 5][idx]], dim=1)
                thu, _ = pers.solve_newton_batched(phs[ip], ws[ip], yp)
            for e in range(E):
                m = np.zeros((6, 6))
                for a in range(6):
                    pr = torch.sigmoid(torch.einsum("d,ndhw->nhw", th[a, e], pht)).unsqueeze(1)
                    m[a] = dice_row_gpu(pr, tm_c)
                pu = torch.sigmoid(torch.einsum("d,ndhw->nhw", thu[e], pht)).unsqueeze(1)
                M["Physics4"][k].append(m)
                P["Physics4"][k].append(dice_row_gpu(pu, tm_c))

        # Physics4 Full (N=478)
        with torch.no_grad():
            th_f = pers.solve_chunked(phs, ws, sm_c.permute(1, 0, 2, 3).contiguous())
            m = np.zeros((6, 6))
            for a in range(6):
                pr = torch.sigmoid(torch.einsum("d,ndhw->nhw", th_f[a], pht)).unsqueeze(1)
                m[a] = dice_row_gpu(pr, tm_c)
            th_pu = pers.solve_chunked(
                torch.cat([phs, phs], dim=0),
                torch.cat([ws, ws], dim=0),
                torch.cat([sm_c[:, 4], sm_c[:, 5]], dim=0).unsqueeze(0),
            )
            pu = torch.sigmoid(torch.einsum("d,ndhw->nhw", th_pu[0], pht)).unsqueeze(1)
            M["Physics4"]["Full"].append(m)
            P["Physics4"]["Full"].append(dice_row_gpu(pu, tm_c))

        # Fcomb-Full-FT K=1, 5, Full
        sf_c = sc["feats"].cuda()
        smu_c = sc["mu"].cuda()
        qf_c = tc["feats"].cuda()
        qmu_c = tc["mu"].cuda()
        for k in KS:
            for e, ci in enumerate(ep_map[k]):
                m = np.zeros((6, 6))
                for a in range(6):
                    pr, _ = run_fcomb_fewshot_ft(
                        fcomb_tmpl, sf_c[ci], smu_c[ci], ws[ci], sm_c[ci, a], qf_c, qmu_c,
                        steps=25, lr=2e-3, l2_w=0.02,
                    )
                    m[a] = dice_row_gpu(pr.cuda(), tm_c)
                pr_p, _ = run_fcomb_fewshot_ft(
                    fcomb_tmpl,
                    torch.cat([sf_c[ci], sf_c[ci]], dim=0),
                    torch.cat([smu_c[ci], smu_c[ci]], dim=0),
                    torch.cat([ws[ci], ws[ci]], dim=0),
                    torch.cat([sm_c[ci, 4], sm_c[ci, 5]], dim=0),
                    qf_c, qmu_c, steps=25, lr=2e-3, l2_w=0.02,
                )
                M["Fcomb-Full-FT"][k].append(m)
                P["Fcomb-Full-FT"][k].append(dice_row_gpu(pr_p.cuda(), tm_c))

        m_ff = np.zeros((6, 6))
        for a in range(6):
            m_ff[a] = fit_eval_fcomb_full(fcomb_tmpl, sf_c, smu_c, ws, sm_c[:, a], qf_c, qmu_c, tm_c, seed=opt.RANDOM_SEED + f * 10 + a)
        p_ff = fit_eval_fcomb_full(
            fcomb_tmpl,
            torch.cat([sf_c, sf_c], dim=0),
            torch.cat([smu_c, smu_c], dim=0),
            torch.cat([ws, ws], dim=0),
            torch.cat([sm_c[:, 4], sm_c[:, 5]], dim=0),
            qf_c, qmu_c, tm_c, seed=opt.RANDOM_SEED + f * 10 + 9,
        )
        M["Fcomb-Full-FT"]["Full"].append(m_ff)
        P["Fcomb-Full-FT"]["Full"].append(p_ff)

        sub_imgs_cpu = sc["imgs"]
        tst_imgs_cpu = tc["imgs"]
        del sb, tb, phs, ws, pht, sf_c, smu_c, qf_c, qmu_c, fcomb_tmpl, sc, tc
        torch.cuda.empty_cache()
        print(f"[F{f}] Physics4 + Fcomb-Full-FT done ({time.time()-tf0:.1f}s)", flush=True)

        # ================================================================
        # 2. Pionono-MLE
        # ================================================================
        pmodel = build_pionono()
        pck = safe_torch_load(f"../models/RIGA_cup_Pionono/Pionono_RIGA_{f}_best.pth", map_location="cpu")
        pmodel.load_state_dict(pck["model"])
        pmodel.eval()
        for p in pmodel.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            pf_sup = torch.cat([pmodel.unet.forward(sub_imgs_cpu[i : i + 32].cuda()) for i in range(0, len(sub_imgs_cpu), 32)], dim=0)
            pf_tst = torch.cat([pmodel.unet.forward(tst_imgs_cpu[i : i + 32].cuda()) for i in range(0, len(tst_imgs_cpu), 32)], dim=0)

        for k in KS:
            for e, ci in enumerate(ep_map[k]):
                m = np.zeros((6, 6))
                for a in range(6):
                    pr, _ = adapt_pionono_unseen_map(pmodel, pf_sup[ci], sm_c[ci, a], pf_tst, steps=50, lr=0.2, prior_coeff=0.0)
                    m[a] = dice_row_gpu(pr.cuda(), tm_c)
                pr_p, _ = adapt_pionono_unseen_map(
                    pmodel,
                    torch.cat([pf_sup[ci], pf_sup[ci]], dim=0),
                    torch.cat([sm_c[ci, 4], sm_c[ci, 5]], dim=0),
                    pf_tst, steps=50, lr=0.2, prior_coeff=0.0,
                )
                M["Pionono-MLE"][k].append(m)
                P["Pionono-MLE"][k].append(dice_row_gpu(pr_p.cuda(), tm_c))

        m_pf = np.zeros((6, 6))
        for a in range(6):
            m_pf[a] = fit_eval_pionono_full(pmodel, pf_sup, sm_c[:, a], pf_tst, tm_c, seed=opt.RANDOM_SEED + f * 10 + a)
        p_pf = fit_eval_pionono_full(
            pmodel,
            torch.cat([pf_sup, pf_sup], dim=0),
            torch.cat([sm_c[:, 4], sm_c[:, 5]], dim=0),
            pf_tst, tm_c, seed=opt.RANDOM_SEED + f * 10 + 9,
        )
        M["Pionono-MLE"]["Full"].append(m_pf)
        P["Pionono-MLE"]["Full"].append(p_pf)

        del pmodel, pf_sup, pf_tst, pck
        torch.cuda.empty_cache()
        print(f"[F{f}] Pionono-MLE done ({time.time()-tf0:.1f}s)", flush=True)

        # ================================================================
        # 3. Ens-Head-FT (converged 5x Deep Ensemble)
        # ================================================================
        members = []
        for mi in range(5):
            mem = EnsembleUnetMember(3).cuda()
            eck = safe_torch_load(f"../models/RIGA_cup_DeepEnsemble/Ens_f{f}_m{mi}_best.pth", map_location="cpu")
            mem.load_state_dict(eck["model"])
            mem.eval()
            members.append(mem)
        es = precompute_ensemble_cache(members, sp.dataset, indices=sub_idx)
        et = precompute_ensemble_cache(members, sp.dataset, loader=tl)
        head_tmpls = [copy.deepcopy(mem.head).cpu() for mem in members]
        del members

        es_b = pers.build_bases(es["imgs"].cuda(), es["p_mean"].cuda(), es["u_map"].cuda())
        ew = es_b["w_hat"]
        ef5_sup = es["feats5"]  # CPU fp16
        ef5_tst = et["feats5"]  # CPU fp16

        for k in KS:
            for e, ci in enumerate(ep_map[k]):
                m = np.zeros((6, 6))
                for a in range(6):
                    pr, _ = run_ensemble_head_ft(
                        head_tmpls, ef5_sup[ci], ew[ci], sm_c[ci, a], ef5_tst,
                        steps=40, lr=2e-2, l2_w=1e-3,
                    )
                    m[a] = dice_row_gpu(pr.cuda(), tm_c)
                pr_p, _ = run_ensemble_head_ft(
                    head_tmpls,
                    torch.cat([ef5_sup[ci], ef5_sup[ci]], dim=0),
                    torch.cat([ew[ci], ew[ci]], dim=0),
                    torch.cat([sm_c[ci, 4], sm_c[ci, 5]], dim=0),
                    ef5_tst, steps=40, lr=2e-2, l2_w=1e-3,
                )
                M["Ens-Head-FT"][k].append(m)
                P["Ens-Head-FT"][k].append(dice_row_gpu(pr_p.cuda(), tm_c))

        m_ef = np.zeros((6, 6))
        for a in range(6):
            m_ef[a] = fit_eval_ens_head_full(head_tmpls, ef5_sup, ew, sm_c[:, a], ef5_tst, tm_c, seed=opt.RANDOM_SEED + f * 10 + a)
        p_ef = fit_eval_ens_head_full(
            head_tmpls,
            torch.cat([ef5_sup, ef5_sup], dim=0),
            torch.cat([ew, ew], dim=0),
            torch.cat([sm_c[:, 4], sm_c[:, 5]], dim=0),
            ef5_tst, tm_c, seed=opt.RANDOM_SEED + f * 10 + 9,
        )
        M["Ens-Head-FT"]["Full"].append(m_ef)
        P["Ens-Head-FT"]["Full"].append(p_ef)

        del es, et, es_b, ew, ef5_sup, ef5_tst, head_tmpls, sm_c, tm_c
        torch.cuda.empty_cache()
        print(f"[F{f}] Ens-Head-FT done ({time.time()-tf0:.1f}s)", flush=True)

    # ====================================================================
    # Build Report
    # ====================================================================
    lines = [
        "BASELINES CROSS-RATER PERSONALIZATION AUDIT [RIGA+ Cup 4-Fold CV]",
        "Protocol: 20 fixed-support episodes for K=1,5 + Full-Subtrain (N=478); rows=fitted rater a, cols=GT rater b (Dice %)",
        "Symmetric pairwise specificity: Δ_swap(i,j) = 0.5 * [(M[i,i]-M[j,i]) + (M[j,j]-M[i,j])]",
        "\nGT mean area (px): " + " ".join(f"{R_NAMES[i]}={x:.0f}" for i, x in enumerate(np.mean(AREAS, 0))),
        "\nInter-rater GT agreement Dice(GT_a, GT_b):",
        "          " + "  ".join(f"{r:>5}" for r in R_NAMES),
    ]
    G = np.mean(GT_AGREE, 0)
    for a in range(6):
        lines.append(f"  {R_NAMES[a]}     " + " ".join(f"{x*100:6.2f}" for x in G[a]))

    # Compact summary table first
    lines.append("\n" + "=" * 104)
    lines.append("COMPACT SUMMARY: R5 vs R6 IDENTIFIABILITY & R3/R4 GAPS")
    lines.append("=" * 104)
    lines.append(
        f"{'Method':<14} {'K':<5} | {'R5_m':>6} {'6->5':>6} {'p56->5':>6} | {'R6_m':>6} {'5->6':>6} {'p56->6':>6} | "
        f"{'Δsw(5,6)':>8} {'gap_R3':>7} {'gap_R4':>7} {'diag-off':>8}"
    )
    for k in stages:
        for meth in METHODS:
            A = np.mean(M[meth][k], axis=0)
            pu = np.mean(P[meth][k], axis=0)
            sw56 = 0.5 * ((A[4, 4] - A[5, 4]) + (A[5, 5] - A[4, 5])) * 100.0
            gap3 = (A[2, 2] - max(A[a, 2] for a in range(6) if a != 2)) * 100.0
            gap4 = (A[3, 3] - max(A[a, 3] for a in range(6) if a != 3)) * 100.0
            diag = np.diag(A)
            offd = (A.sum() - diag.sum()) / 30.0
            lines.append(
                f"{meth:<14} {str(k):<5} | {A[4,4]*100:6.2f} {A[5,4]*100:6.2f} {pu[4]*100:6.2f} | "
                f"{A[5,5]*100:6.2f} {A[4,5]*100:6.2f} {pu[5]*100:6.2f} | "
                f"{sw56:+8.3f} {gap3:+7.2f} {gap4:+7.2f} {(diag.mean()-offd)*100:+8.3f}"
            )

    lines.append("\n" + "=" * 104)
    lines.append("FULL 6x6 MATRICES")
    lines.append("=" * 104)
    for meth in METHODS:
        for k in stages:
            lines.append(format_matrix_section(meth, k, M[meth][k], P[meth][k]))

    lines.append(f"\nElapsed: {time.time() - t0:.1f}s\n")
    rep = "\n".join(lines)
    print(rep)
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(rep)
    print(f"Saved report to {OUT_REPORT}")


if __name__ == "__main__":
    main()