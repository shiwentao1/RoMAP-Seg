"""Unit and numerical-parity tests for RoMAPPersonalizer."""

import os
import sys
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from romap_seg import RoMAPPersonalizer, compute_3d_z_context


def _synthetic_batch(N, C, H=64, W=64, seed=42):
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H), torch.linspace(-1.0, 1.0, W), indexing="ij"
    )
    rr = torch.sqrt(xx * xx + yy * yy).unsqueeze(0).unsqueeze(0)
    imgs = torch.randn(N, C, H, W, generator=g) * 0.25 + (rr < 0.45).float() * 0.6
    p_mean = torch.sigmoid(6.0 * (0.45 - rr) + 0.3 * torch.randn(N, 1, H, W, generator=g))
    u_map = (p_mean * (1.0 - p_mean)).clamp(min=1e-4)
    return imgs, p_mean, u_map, rr


def test_all_modes_and_channels():
    for mode in RoMAPPersonalizer.VALID_MODES:
        pers = RoMAPPersonalizer(mode=mode)
        for C in (3, 1):
            sup_x, sup_p, sup_u, rr = _synthetic_batch(5, C, seed=100 + C)
            qry_x, qry_p, qry_u, _ = _synthetic_batch(4, C, seed=200 + C)
            sup_y1 = (rr[:, 0] < 0.38).float().expand(1, 64, 64)
            sup_y5 = (rr[:, 0] < 0.38).float().expand(5, 64, 64)
            sup_ym = torch.stack(
                [
                    (rr[:, 0] < 0.35).float().expand(5, 64, 64),
                    (rr[:, 0] < 0.52).float().expand(5, 64, 64),
                ],
                dim=0,
            )

            th1 = pers.fit_rater(sup_x[:1], sup_p[:1], sup_u[:1], sup_y1)
            th5 = pers.fit_rater(sup_x, sup_p, sup_u, sup_y5)
            thm = pers.fit_rater(sup_x, sup_p, sup_u, sup_ym)

            assert th1.shape == (pers.num_params,)
            assert th5.shape == (pers.num_params,)
            assert thm.shape == (2, pers.num_params)

            pr1 = pers.predict(qry_x, qry_p, qry_u, th5)
            prm = pers.predict(qry_x, qry_p, qry_u, thm)
            assert pr1.shape == (4, 64, 64) and prm.shape == (4, 2, 64, 64)
            assert torch.isfinite(pr1).all() and (pr1 >= 0.0).all() and (pr1 <= 1.0).all()
            assert prm[:, 0].mean() < prm[:, 1].mean()
    print("[PASS] test_all_modes_and_channels")


def test_empty_masks_and_permutation_invariance():
    pers = RoMAPPersonalizer(mode="physics4")
    sup_x, sup_p, sup_u, rr = _synthetic_batch(5, 1, seed=7)
    sup_y_empty = torch.zeros(5, 64, 64)
    th_e = pers.fit_rater(sup_x, sup_p, sup_u, sup_y_empty)
    assert torch.isfinite(th_e).all() and th_e[1] < 0.0

    sup_y = (rr[:, 0] < 0.42).float().expand(5, 64, 64)
    perm = torch.tensor([3, 0, 4, 1, 2])
    th_a = pers.fit_rater(sup_x, sup_p, sup_u, sup_y)
    th_b = pers.fit_rater(sup_x[perm], sup_p[perm], sup_u[perm], sup_y[perm])
    perm_err = float((th_a - th_b).abs().max().item())
    assert perm_err < 1e-6, f"Permutation error {perm_err}"
    print(f"[PASS] test_empty_masks_and_permutation_invariance (perm_err={perm_err:.2e})")


def test_3d_volumetric_mode():
    D, H, W = 20, 48, 48
    g = torch.Generator().manual_seed(123)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H), torch.linspace(-1.0, 1.0, W), indexing="ij"
    )
    rr = torch.sqrt(xx * xx + yy * yy).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    z = torch.linspace(-1.0, 1.0, D).view(D, 1, 1, 1)
    # 3D ellipsoid consensus probability
    r_z = (0.55 * (1.0 - 0.65 * z * z)).clamp(min=0.12)
    p_mean = torch.sigmoid(8.0 * (r_z - rr))
    u_map = (p_mean * (1.0 - p_mean)).clamp(min=1e-4)
    imgs = torch.randn(D, 3, H, W, generator=g) * 0.2 + (p_mean > 0.5).float() * 0.5

    # a1-like: narrower core, longer z-span; a4-like: wider core, shorter z-caps
    r_a1 = (0.45 * (1.0 - 0.45 * z * z)).clamp(min=0.10)
    r_a4 = (0.64 * (1.0 - 1.15 * z * z)).clamp(min=-0.20)
    y_a1 = (rr < r_a1)[:, 0].float()
    y_a4 = (rr < r_a4)[:, 0].float()

    pers3d = RoMAPPersonalizer(mode="physics6_3d")
    pers2d = RoMAPPersonalizer(mode="physics4")
    z_ctx = compute_3d_z_context(p_mean)
    assert z_ctx.shape == (D, 2, 1, 1) and torch.isfinite(z_ctx).all()

    th_a1 = pers3d.fit_rater(imgs, p_mean, u_map, y_a1, z_ctx=z_ctx)
    th_a4 = pers3d.fit_rater(imgs, p_mean, u_map, y_a4, z_ctx=z_ctx)
    assert th_a1.shape == (6,) and th_a4.shape == (6,)
    assert torch.isfinite(th_a1).all() and torch.isfinite(th_a4).all()
    assert th_a4[5] < th_a1[5], f"Expected negative z_cap shift for a4 vs a1: {th_a4[5]:.4f} vs {th_a1[5]:.4f}"

    pr_a4 = pers3d.predict(imgs, p_mean, u_map, th_a4, z_ctx=z_ctx)
    assert pr_a4.shape == (D, H, W) and torch.isfinite(pr_a4).all()

    # D=1 slice must reduce cleanly to physics4 (zero z-context channels)
    b3_1 = pers3d.build_bases(imgs[:1], p_mean[:1], u_map[:1])
    b2_1 = pers2d.build_bases(imgs[:1], p_mean[:1], u_map[:1])
    assert float((b3_1["phi"][:, :4] - b2_1["phi"]).abs().max().item()) < 1e-6
    assert float(b3_1["phi"][:, 4:].abs().max().item()) == 0.0

    # Volume-level normalization keeps total weight across entire 3D volume <= 1.0
    bv = pers3d.build_bases(imgs, p_mean, u_map, z_ctx=z_ctx, volume_level=True)
    w_tot = float(bv["w_hat"].sum().item())
    assert 0.0 < w_tot <= 1.0, f"Unexpected 3D volume total weight: {w_tot}"
    th_a1_v = pers3d.fit_rater(imgs, p_mean, u_map, y_a1, z_ctx=z_ctx, volume_level=True)
    th_a4_v = pers3d.fit_rater(imgs, p_mean, u_map, y_a4, z_ctx=z_ctx, volume_level=True)
    assert th_a4_v[5] < th_a1_v[5], f"VolNorm z_cap failed: {th_a4_v[5]:.4f} vs {th_a1_v[5]:.4f}"
    print(
        f"[PASS] test_3d_volumetric_mode (z_cap a4={th_a4[5].item():+.3f} < a1={th_a1[5].item():+.3f}; "
        f"vol_norm w_sum={w_tot:.3f}, a4={th_a4_v[5].item():+.3f} < a1={th_a1_v[5].item():+.3f})"
    )


def test_optional_remote_parity():
    from romap_seg.paths import LEGACY_DPERSONA_CODE_DIR, setup_runtime

    if not os.path.isdir(LEGACY_DPERSONA_CODE_DIR) or not torch.cuda.is_available():
        print("[SKIP] test_optional_remote_parity (legacy backbone code or CUDA unavailable)")
        return
    setup_runtime(chdir_legacy=True)
    from lib.UCSPersona import UCSPersona
    from romap_seg.eval_core import (
        BASIS_SPECS,
        build_agnostic_bases,
        make_lam_vec,
        solve_convex_map_newton,
    )

    net = UCSPersona(
        input_channels=3,
        num_classes=1,
        latent_dim=6,
        no_convs_fcomb=4,
        num_experts=4,
        use_ddc=True,
        arch="ucsp_full",
    ).cuda().eval()
    dev = next(net.parameters()).device
    imgs = torch.rand(3, 3, 64, 64, device=dev)
    with torch.no_grad():
        _, _, _, p_mean, u_map = net.extract_stage1_rulers(imgs)
        ref = build_agnostic_bases(net, imgs)

    for mode, key in [("b0_roi", "B0_Global2"), ("physics5", "Physics5")]:
        ch_idx = BASIS_SPECS[key]
        pers = RoMAPPersonalizer(mode=mode)
        out = pers.build_bases(imgs, p_mean, u_map)
        phi_diff = float((out["phi"] - ref["phi11"][:, ch_idx]).abs().max().item())
        w_diff = float((out["w_hat"] - ref["w_hat"]).abs().max().item())
        assert phi_diff < 1e-5 and w_diff < 1e-6, f"{mode}: phi_diff={phi_diff}, w_diff={w_diff}"

        y_k = (p_mean[:, 0] > 0.5).float().unsqueeze(0).expand(2, -1, -1, -1)
        th_new, _ = pers.solve_newton_batched(
            out["phi"].unsqueeze(0).expand(2, -1, -1, -1, -1),
            out["w_hat"].unsqueeze(0).expand(2, -1, -1, -1, -1),
            y_k,
        )
        lam = make_lam_vec(ch_idx, 0.8, 0.2, 1.5, device=dev)
        th_ref, _ = solve_convex_map_newton(
            ref["phi11"][:, ch_idx].unsqueeze(0).expand(2, -1, -1, -1, -1),
            ref["w_hat"].unsqueeze(0).expand(2, -1, -1, -1, -1),
            y_k,
            lam,
        )
        th_diff = float((th_new - th_ref).abs().max().item())
        assert th_diff < 1e-5, f"{mode}: th_diff={th_diff}"
    print("[PASS] test_optional_remote_parity (max|diff| < 1e-5)")


if __name__ == "__main__":
    test_all_modes_and_channels()
    test_empty_masks_and_permutation_invariance()
    test_3d_volumetric_mode()
    test_optional_remote_parity()
    print("ALL TESTS PASSED")
