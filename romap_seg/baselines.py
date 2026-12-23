"""Shared external and backbone-specific adaptation baselines for RoMAP-Seg."""

import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from dataloader.riga_dataset import preprocess_riga_batch
from pionono_models.model_headless import UnetHeadless
from pionono_models.model_pionono import PiononoModel

Z_PRIOR_SIGMA = 2.0


def run_fcomb_lastlayer_ft(fcomb_template, sup_feats, sup_mu, sup_w_hat, sup_y, qry_feats, qry_mu, steps=25, lr=2e-3, l2_w=0.02):
    """
    Low-DoF neural baseline: freezes `fcomb.layers` and adapts ONLY `fcomb.last_layer`
    (17 parameters: 1x1 conv weight + bias) with the identical loss and L2 anchor.
    """
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fcomb = copy.deepcopy(fcomb_template).cuda()
    fcomb.eval()
    for p in fcomb.layers.parameters():
        p.requires_grad_(False)
    params = [p for p in fcomb.last_layer.parameters()]
    for p in params:
        p.requires_grad_(True)
    orig_params = [p.detach().clone() for p in params]
    opt = torch.optim.Adam(params, lr=lr)

    _, _, H, W = sup_feats.shape
    z_sup = sup_mu.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
    with torch.no_grad():
        feat_fixed = fcomb.layers(torch.cat([sup_feats, z_sup], dim=1))
    wf = sup_w_hat.squeeze(1)

    for _ in range(steps):
        opt.zero_grad()
        logits = fcomb.last_layer(feat_fixed).squeeze(1)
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
