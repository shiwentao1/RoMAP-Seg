"""Core backbone-agnostic ROI-Weighted Convex Tempered-MAP personalizer (RoMAP-Seg)."""

import math
import torch
import torch.nn.functional as F


def safe_torch_load(path, map_location=None):
    """Compatible torch.load across PyTorch <2.6 and >=2.6 (weights_only default)."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


class RoMAPPersonalizer:
    """
    Backbone-agnostic, zero-training ROI-Weighted Convex Tempered-MAP personalizer.

    Requires ONLY image inputs `imgs`, frozen consensus probabilities `p_mean`, and
    pixelwise uncertainty maps `u_map` from any probabilistic or ensemble backbone
    (Prob. U-Net, Deep Ensemble, or Foundation Model).

    Modes:
      - 'platt_uniform': [l, 1] with uniform pixel weighting 1 / (H * W)
      - 'b0_roi':        [l, 1] with y-independent uncertainty ROI weighting w_roi
      - 'physics4':      [l, 1, w_soft*u_norm, w_soft*c_fisher] with w_roi (default)
      - 'physics5':      [l, 1, w_soft*u_norm, w_soft*c_fisher, w_soft*g_perp] with w_roi
      - 'physics6_3d':   [l, 1, w_soft*u_norm, w_soft*c_fisher, w_soft*z_signed, w_soft*z_cap] with w_roi
    """

    VALID_MODES = ("platt_uniform", "b0_roi", "physics4", "physics5", "physics6_3d")

    def __init__(self, mode="physics4", lam_a=0.8, lam_b=0.2, lam_v=1.5):
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from {self.VALID_MODES}.")
        self.mode = mode
        self.lam_a = float(lam_a)
        self.lam_b = float(lam_b)
        self.lam_v = float(lam_v)

    @property
    def num_params(self):
        return {
            "platt_uniform": 2,
            "b0_roi": 2,
            "physics4": 4,
            "physics5": 5,
            "physics6_3d": 6,
        }[self.mode]

    def make_lam_vec(self, device="cpu", dtype=torch.float32):
        vals = [self.lam_a, self.lam_b] + [self.lam_v] * (self.num_params - 2)
        return torch.tensor(vals, device=device, dtype=dtype)

    @torch.no_grad()
    def build_bases(self, imgs, p_mean, u_map, z_ctx=None, volume_level=False):
        """
        Builds morphology- and modality-agnostic basis tensor `phi` (N, D, H, W),
        strictly y-independent ROI weights `w_hat` (N, 1, H, W), and binary ROI mask `roi_bin`.

        For `mode='physics6_3d'`, `z_ctx` (optional `(N, 2, 1, 1)` or `(N, 2, H, W)`) supplies
        `[z_signed, z_cap]` derived from each 3D patient's frozen `p_mean` volume. If omitted,
        `compute_3d_z_context(p_mean)` is computed treating `N` as one contiguous 3D volume
        (and returns zeros when `N == 1`, reducing gracefully to `physics4`).

        When `volume_level=True`, peak uncertainty and total ROI weight are normalized across
        the entire contiguous 3D volume `(N, H, W)` so empty slices do not amplify tiny noise
        and total data weight per 3D patient stays ≈ 1.0 (1:1 prior scale match with 2D).
        """
        if p_mean.ndim == 3:
            p_mean = p_mean.unsqueeze(1)
        if u_map.ndim == 3:
            u_map = u_map.unsqueeze(1)
        N, C, H, W = imgs.shape

        l = torch.logit(p_mean.clamp(1e-4, 1.0 - 1e-4))
        ones = torch.ones_like(l)

        if volume_level:
            peak = u_map.amax().clamp(min=1e-4)
        else:
            peak = u_map.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-4)
        u_norm = (u_map / peak).clamp(0.0, 1.0)
        roi_bin = F.max_pool2d((p_mean > 0.01).float(), kernel_size=7, stride=1, padding=3)

        if self.mode == "platt_uniform":
            denom = float(N * H * W) if volume_level else float(H * W)
            w_hat = torch.full_like(l, 1.0 / denom)
            return {"phi": torch.cat([l, ones], dim=1), "w_hat": w_hat, "roi_bin": roi_bin}

        w_roi = u_norm + 0.05 * roi_bin
        if volume_level:
            w_hat = w_roi / (w_roi.sum() + 16.0)
        else:
            w_hat = w_roi / (w_roi.sum(dim=(-2, -1), keepdim=True) + 16.0)

        if self.mode == "b0_roi":
            return {"phi": torch.cat([l, ones], dim=1), "w_hat": w_hat, "roi_bin": roi_bin}

        w_soft = 0.12 + 0.88 * u_norm

        # Foreground-vs-ring Fisher contrast c_fisher
        fg_mask = (p_mean > 0.5).float()
        ring_mask = (
            F.max_pool2d((p_mean > 0.05).float(), kernel_size=9, stride=1, padding=4) - fg_mask
        ).clamp(0.0, 1.0)
        fg_cnt = fg_mask.sum(dim=(-2, -1), keepdim=True)
        rg_cnt = ring_mask.sum(dim=(-2, -1), keepdim=True)
        mu_fg = (imgs * fg_mask).sum(dim=(-2, -1), keepdim=True) / fg_cnt.clamp(min=1.0)
        mu_rg = (imgs * ring_mask).sum(dim=(-2, -1), keepdim=True) / rg_cnt.clamp(min=1.0)
        diff_v = mu_fg - mu_rg
        v_norm = torch.linalg.norm(diff_v, dim=1, keepdim=True)
        fallback_v = torch.full_like(diff_v, 1.0 / math.sqrt(float(C)))
        v_hat = torch.where(
            (fg_cnt >= 1.0) & (rg_cnt >= 1.0) & (v_norm > 1e-5),
            diff_v / v_norm.clamp(min=1e-5),
            fallback_v,
        )
        proj = (imgs * v_hat).sum(dim=1, keepdim=True)

        m_roi = (p_mean > 0.05).float()
        m_cnt = m_roi.sum(dim=(-2, -1), keepdim=True)
        r_mean = (proj * m_roi).sum(dim=(-2, -1), keepdim=True) / m_cnt.clamp(min=1.0)
        r_var = (((proj - r_mean) ** 2) * m_roi).sum(dim=(-2, -1), keepdim=True) / m_cnt.clamp(min=1.0)
        r_std = torch.sqrt(r_var).clamp(min=1e-4)
        f_mean = proj.mean(dim=(-2, -1), keepdim=True)
        f_std = proj.std(dim=(-2, -1), unbiased=False, keepdim=True).clamp(min=1e-4)
        c_fisher = torch.where(
            m_cnt >= 4.0,
            ((proj - r_mean) / r_std).clamp(-3.0, 3.0),
            ((proj - f_mean) / f_std).clamp(-3.0, 3.0),
        )

        channels = [l, ones, w_soft * u_norm, w_soft * c_fisher]

        if self.mode == "physics5":
            p_pad = F.pad(p_mean, (1, 1, 1, 1), mode="replicate")
            c_pad = F.pad(c_fisher, (1, 1, 1, 1), mode="replicate")
            dp_x = 0.5 * (p_pad[:, :, 1:-1, 2:] - p_pad[:, :, 1:-1, :-2])
            dp_y = 0.5 * (p_pad[:, :, 2:, 1:-1] - p_pad[:, :, :-2, 1:-1])
            dc_x = 0.5 * (c_pad[:, :, 1:-1, 2:] - c_pad[:, :, 1:-1, :-2])
            dc_y = 0.5 * (c_pad[:, :, 2:, 1:-1] - c_pad[:, :, :-2, 1:-1])
            grad_mag = torch.sqrt(dp_x * dp_x + dp_y * dp_y) + 1e-4
            nx = -dp_x / grad_mag
            ny = -dp_y / grad_mag
            g_perp = (nx * dc_x + ny * dc_y).clamp(-3.0, 3.0)
            channels.append(w_soft * g_perp)
        elif self.mode == "physics6_3d":
            if z_ctx is None:
                z_ctx_t = compute_3d_z_context(p_mean)
            else:
                z_ctx_t = z_ctx.to(device=l.device, dtype=l.dtype)
            if z_ctx_t.ndim == 2:
                z_ctx_t = z_ctx_t.unsqueeze(-1).unsqueeze(-1)
            z_ctx_hw = z_ctx_t.expand(N, 2, H, W)
            channels.append(w_soft * z_ctx_hw[:, 0:1])
            channels.append(w_soft * z_ctx_hw[:, 1:2])

        return {"phi": torch.cat(channels, dim=1), "w_hat": w_hat, "roi_bin": roi_bin}

    @torch.no_grad()
    def solve_newton_batched(self, phi_k, w_hat_k, y_k, max_iters=12, tol=1e-5):
        """
        Batched strictly convex damped Newton-Raphson with trust-region norm scaling
        and vectorized Armijo backtracking line search.
          phi_k:   (M, K, D, H, W)
          w_hat_k: (M, K, 1, H, W)
          y_k:     (M, K, H, W)
        Returns (theta_star (M, D), H_star (M, D, D)).
        """
        M, _, D, _, _ = phi_k.shape
        device = phi_k.device
        dtype = phi_k.dtype
        lam_vec = self.make_lam_vec(device=device, dtype=dtype)
        w_flat = w_hat_k.squeeze(2)

        theta0 = torch.zeros(D, device=device, dtype=dtype)
        theta0[0] = 1.0
        theta = theta0.unsqueeze(0).expand(M, D).clone()
        lam_mat = torch.diag(lam_vec).unsqueeze(0)
        eye = torch.eye(D, device=device, dtype=dtype).unsqueeze(0)

        def _obj(th):
            logits = torch.einsum("md,mkdhw->mkhw", th, phi_k)
            nll = F.softplus(logits) - y_k * logits
            data_l = (w_flat * nll).sum(dim=(1, 2, 3))
            prior_l = 0.5 * (((th - theta0.unsqueeze(0)) ** 2) * lam_vec.unsqueeze(0)).sum(dim=1)
            return data_l + prior_l, logits

        obj_cur, logits_cur = _obj(theta)
        alphas = torch.tensor([1.0, 0.5, 0.25, 0.125, 0.0625], device=device, dtype=dtype)

        for _ in range(max_iters):
            prob = torch.sigmoid(logits_cur)
            pq = (prob * (1.0 - prob)).clamp(min=1e-6)
            err = prob - y_k

            g = (theta - theta0.unsqueeze(0)) * lam_vec.unsqueeze(0) + torch.einsum(
                "mkhw,mkdhw->md", w_flat * err, phi_k
            )
            hess = (
                lam_mat.expand(M, D, D)
                + torch.einsum("mkhw,mkdhw,mkehw->mde", w_flat * pq, phi_k, phi_k)
                + 1e-5 * eye
            )

            delta = torch.linalg.solve(hess, g.unsqueeze(-1)).squeeze(-1)
            d_norm = torch.linalg.norm(delta, dim=1, keepdim=True)
            if float(d_norm.max().item()) < tol:
                break

            step_dir = delta * torch.clamp(2.0 / (d_norm + 1e-8), max=1.0)
            g_dot_d = (g * step_dir).sum(dim=1)

            accepted = torch.zeros(M, dtype=torch.bool, device=device)
            for a in alphas:
                rem = ~accepted
                if not rem.any():
                    break
                th_try = theta - a * step_dir
                th_try[:, 0] = th_try[:, 0].clamp(0.20, 4.0)
                obj_try, lg_try = _obj(th_try)
                ok = rem & (obj_try <= obj_cur - 1e-4 * a * g_dot_d)
                if ok.any():
                    theta = torch.where(ok.unsqueeze(1), th_try, theta)
                    obj_cur = torch.where(ok, obj_try, obj_cur)
                    logits_cur = torch.where(ok.view(M, 1, 1, 1), lg_try, logits_cur)
                    accepted = accepted | ok

        prob_f = torch.sigmoid(logits_cur)
        pq_f = (prob_f * (1.0 - prob_f)).clamp(min=1e-6)
        H_star = (
            lam_mat.expand(M, D, D)
            + torch.einsum("mkhw,mkdhw,mkehw->mde", w_flat * pq_f, phi_k, phi_k)
            + 1e-5 * eye
        )
        assert not torch.isnan(theta).any() and not torch.isnan(H_star).any()
        return theta, H_star

    @torch.no_grad()
    def solve_chunked(self, phi_sup, w_hat_sup, y_sup, max_iters=12, chunk_size=64):
        """
        Memory-safe solver for large support banks:
          phi_sup:   (N, D, H, W)
          w_hat_sup: (N, 1, H, W)
          y_sup:     (R, N, H, W)
        Returns theta_r (R, D).
        """
        N, D, _, _ = phi_sup.shape
        R = y_sup.shape[0]
        device = phi_sup.device
        dtype = phi_sup.dtype
        lam_vec = self.make_lam_vec(device=device, dtype=dtype)

        theta0 = torch.zeros(D, device=device, dtype=dtype)
        theta0[0] = 1.0
        theta = theta0.unsqueeze(0).expand(R, D).clone()
        lam_mat = torch.diag(lam_vec).unsqueeze(0)
        eye = torch.eye(D, device=device, dtype=dtype).unsqueeze(0)

        def _obj_chunked(th):
            tot = 0.5 * (((th - theta0.unsqueeze(0)) ** 2) * lam_vec.unsqueeze(0)).sum(dim=1)
            for i0 in range(0, N, chunk_size):
                i1 = min(i0 + chunk_size, N)
                lg = torch.einsum("rd,cdhw->rchw", th, phi_sup[i0:i1])
                nll = F.softplus(lg) - y_sup[:, i0:i1] * lg
                tot = tot + (w_hat_sup[i0:i1, 0].unsqueeze(0) * nll).sum(dim=(1, 2, 3))
            return tot

        obj_cur = _obj_chunked(theta)
        for _ in range(max_iters):
            g = (theta - theta0.unsqueeze(0)) * lam_vec.unsqueeze(0)
            hess = lam_mat.expand(R, D, D).clone()
            for i0 in range(0, N, chunk_size):
                i1 = min(i0 + chunk_size, N)
                ph = phi_sup[i0:i1]
                wf = w_hat_sup[i0:i1, 0].unsqueeze(0)
                ys = y_sup[:, i0:i1]
                lg = torch.einsum("rd,cdhw->rchw", theta, ph)
                pr = torch.sigmoid(lg)
                pq = (pr * (1.0 - pr)).clamp(min=1e-6)
                g = g + torch.einsum("rchw,cdhw->rd", wf * (pr - ys), ph)
                hess = hess + torch.einsum("rchw,cdhw,cehw->rde", wf * pq, ph, ph)
            hess = hess + 1e-5 * eye
            delta = torch.linalg.solve(hess, g.unsqueeze(-1)).squeeze(-1)
            d_norm = torch.linalg.norm(delta, dim=1, keepdim=True)
            if float(d_norm.max().item()) < 1e-5:
                break
            step_dir = delta * torch.clamp(2.0 / (d_norm + 1e-8), max=1.0)
            g_dot_d = (g * step_dir).sum(dim=1)
            for a in (1.0, 0.5, 0.25, 0.125, 0.0625):
                th_try = theta - a * step_dir
                th_try[:, 0] = th_try[:, 0].clamp(0.20, 4.0)
                obj_try = _obj_chunked(th_try)
                ok = obj_try <= obj_cur - 1e-4 * a * g_dot_d
                if ok.any():
                    theta = torch.where(ok.unsqueeze(1), th_try, theta)
                    obj_cur = torch.where(ok, obj_try, obj_cur)
                if ok.all():
                    break
        return theta

    @torch.no_grad()
    def fit_rater(self, sup_imgs, sup_p_mean, sup_u_map, sup_masks, z_ctx=None, volume_level=False):
        """
        Fits MAP personalization parameter vector(s) from K labeled support scans.
          sup_masks: (K, H, W) or (K, 1, H, W) -> returns theta (D,)
                     (R, K, H, W)              -> returns theta (R, D)
        """
        bases = self.build_bases(
            sup_imgs, sup_p_mean, sup_u_map, z_ctx=z_ctx, volume_level=volume_level
        )
        phi = bases["phi"]
        w_hat = bases["w_hat"]

        single_rater = False
        if sup_masks.ndim == 3:
            y = sup_masks.unsqueeze(0).float()
            single_rater = True
        elif sup_masks.ndim == 4 and sup_masks.shape[1] == 1 and sup_masks.shape[0] == phi.shape[0]:
            y = sup_masks.squeeze(1).unsqueeze(0).float()
            single_rater = True
        elif sup_masks.ndim == 4:
            y = sup_masks.float()
        else:
            raise ValueError(f"Unsupported sup_masks shape: {tuple(sup_masks.shape)}")

        R, K, _, _ = y.shape
        if K <= 32:
            th, _ = self.solve_newton_batched(
                phi.unsqueeze(0).expand(R, -1, -1, -1, -1),
                w_hat.unsqueeze(0).expand(R, -1, -1, -1, -1),
                y,
            )
        else:
            th = self.solve_chunked(phi, w_hat, y)
        return th[0] if single_rater else th

    @torch.no_grad()
    def predict(self, qry_imgs, qry_p_mean, qry_u_map, theta_r, z_ctx=None, volume_level=False):
        """
        Applies fitted parameter vector(s) `theta_r` to unseen query images.
          theta_r: (D,) -> returns probs (N, H, W)
                   (R, D) -> returns probs (N, R, H, W)
        """
        phi = self.build_bases(
            qry_imgs, qry_p_mean, qry_u_map, z_ctx=z_ctx, volume_level=volume_level
        )["phi"]
        if theta_r.ndim == 1:
            logits = torch.einsum("d,ndhw->nhw", theta_r, phi)
        elif theta_r.ndim == 2:
            logits = torch.einsum("rd,ndhw->nrhw", theta_r, phi)
        else:
            raise ValueError(f"Unsupported theta_r shape: {tuple(theta_r.shape)}")
        return torch.sigmoid(logits)


def compute_3d_z_context(p_mean_vol):
    """Compute strictly y-independent longitudinal 3D Z-context `[z_signed, z_cap]` per slice.

    Args:
        p_mean_vol: Tensor of shape `(D, 1, H, W)` or `(D, H, W)` containing frozen
            consensus probabilities for one contiguous 3D patient volume.
    Returns:
        Tensor of shape `(D, 2, 1, 1)` containing `[z_signed, z_cap]`, or all zeros
        when `D <= 1` or the consensus volume mass is negligible.
    """
    if p_mean_vol.ndim == 4:
        D = p_mean_vol.shape[0]
        m_z = p_mean_vol[:, 0].reshape(D, -1).sum(dim=1)
    elif p_mean_vol.ndim == 3:
        D = p_mean_vol.shape[0]
        m_z = p_mean_vol.reshape(D, -1).sum(dim=1)
    else:
        raise ValueError(f"Expected 3D or 4D p_mean_vol, got shape {tuple(p_mean_vol.shape)}")

    device = p_mean_vol.device
    dtype = p_mean_vol.dtype
    if D <= 1:
        return torch.zeros(D, 2, 1, 1, device=device, dtype=dtype)

    mass = m_z.sum()
    if float(mass.item()) < 1e-3:
        return torch.zeros(D, 2, 1, 1, device=device, dtype=dtype)

    z = torch.arange(D, device=device, dtype=dtype)
    z0 = (z * m_z).sum() / mass
    sigma_z = torch.sqrt((((z - z0) ** 2) * m_z).sum() / mass).clamp(min=1.0)
    z_norm = (z - z0) / sigma_z
    z_signed = z_norm.clamp(-2.0, 2.0)
    z_cap = (z_norm * z_norm - 1.0).clamp(-1.0, 2.0)
    return torch.stack([z_signed, z_cap], dim=1).unsqueeze(-1).unsqueeze(-1)


# Backward-compatible alias for earlier drafts and checkpoints
ConvexPhysicsPersonalizer = RoMAPPersonalizer
