"""Generate 5 publication- and slide-ready figures for RoMAP-Seg group meeting.

All quantitative data are copied verbatim from verified reports in:
  RoMAP-Seg/reports/01..11_*.txt
Backend: Python (Matplotlib only, Agg headless renderer).
Outputs: SVG (editable text), PDF (TrueType fonttype 42), PNG (300 DPI)
         plus alignment QA JSON/SVG under RoMAP-Seg/figures/qa/.
"""

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.transforms import ScaledTranslation
import numpy as np

# Register nature-figure QA helper directory
_NF_SCRIPTS = r"C:\Users\Lenovo\.gemini\config\plugins\nature-skills\skills\nature-figure\scripts"
if _NF_SCRIPTS not in sys.path:
    sys.path.insert(0, _NF_SCRIPTS)

from audit_panel_alignment import require_matplotlib_panel_alignment

# ---------------------------------------------------------------------------
# Global style (slide-ready clarity + Nature publication conventions)
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 9.5,
    "axes.labelsize": 10.0,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.0,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 1.0,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "legend.frameon": False,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})

# Unified colorblind-safe palette
C = {
    "romap": "#0F4D92",       # Hero Royal Blue (RoMAP-2D / RoMAP-3D t=0.5)
    "romap_bayes": "#0E8A8A", # Teal (RoMAP-3D Bayes)
    "b0_roi": "#5B8FD6",      # Steel Blue
    "fcomb": "#B64342",       # Brick Red (Fcomb-Full-FT / Ens-Head-FT)
    "pionono": "#8A4F9E",     # Violet
    "lora": "#D9822B",        # Amber
    "platt": "#595959",       # Dark Gray
    "bitfit": "#8C8C8C",      # Mid Gray
    "cm": "#B0B0B0",          # Light Gray
    "ref": "#333333",         # 0-shot reference line
    "ink": "#1E242B",         # Dark text ink
    "box_bg": "#F3F5F8",      # Neutral pale container
    "box_edge": "#8C96A6",    # Neutral container edge
    "hero_bg": "#EBF2FA",     # Pale Royal Blue tint
    "teal_bg": "#EAF5F5",     # Pale Teal tint
}

OUT_DIR = Path(__file__).resolve().parent
QA_DIR = OUT_DIR / "qa"
OUT_DIR.mkdir(parents=True, exist_ok=True)
QA_DIR.mkdir(parents=True, exist_ok=True)


def add_panel_label(ax, label, x_offset_pt=-22, y_offset_pt=10, fontsize=12.5):
    """Fixed physical point offset keeps panel letters aligned across heights."""
    offset = ScaledTranslation(
        x_offset_pt / 72.0,
        y_offset_pt / 72.0,
        ax.figure.dpi_scale_trans,
    )
    ax.text(
        0.0, 1.0, label,
        transform=ax.transAxes + offset,
        fontsize=fontsize,
        fontweight="bold",
        color=C["ink"],
        ha="left",
        va="bottom",
    )


def is_dark(rgba):
    r, g, b = rgba[0], rgba[1], rgba[2]
    return (0.299 * r + 0.587 * g + 0.114 * b) < 0.55


def save_fig(fig, stem, run_alignment=True, align_kwargs=None, dpi=300):
    """Run mandatory panel alignment gate (for multi-panel figs) and export."""
    if run_alignment:
        kw = {} if align_kwargs is None else dict(align_kwargs)
        require_matplotlib_panel_alignment(
            fig,
            json_out=str(QA_DIR / f"{stem}.alignment.json"),
            overlay_svg=str(QA_DIR / f"{stem}.alignment.svg"),
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=True,
            strict=True,
            **kw,
        )
    fig.savefig(OUT_DIR / f"{stem}.svg")
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=dpi)
    plt.close(fig)
    print(f"Saved {stem}.{{svg,pdf,png}}")


# ---------------------------------------------------------------------------
# Figure 1: RoMAP-Seg Architecture Schematic (single vector plate)
# ---------------------------------------------------------------------------
def build_fig1_architecture():
    fig = plt.figure(figsize=(11.0, 4.35))
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96])
    ax.set_xlim(0, 11.0)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    # Title bar
    ax.text(
        5.5, 4.02,
        "RoMAP-Seg: Zero-Training, Backbone-Agnostic Test-Time Personalization",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color=C["ink"],
    )
    ax.text(
        5.5, 3.70,
        "Strictly convex ROI-weighted Tempered-MAP solver  |  No backpropagation  |  Order-invariant  |  2D (4 params) & 3D (6 params)",
        ha="center", va="center", fontsize=8.8, color="#4A5568",
    )

    def draw_card(x, y, w, h, header, body_lines, fc, ec, hc, lw=1.2, hh=0.46, header_fs=9.0, body_fs=8.0):
        # Outer card
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.09",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
        ))
        # Header strip
        ax.add_patch(FancyBboxPatch(
            (x, y + h - hh), w, hh,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=hc, edgecolor=ec, linewidth=0.8, zorder=3,
        ))
        ax.text(
            x + w / 2, y + h - hh / 2, header,
            ha="center", va="center", fontsize=header_fs, fontweight="bold",
            color="white", zorder=4,
        )
        # Body text lines evenly spaced inside remaining area
        body_top = y + h - hh - 0.12
        body_bot = y + 0.12
        n = len(body_lines)
        ys = np.linspace(body_top - 0.08, body_bot + 0.08, n) if n > 1 else [(body_top + body_bot) / 2]
        for yi, (txt, fw, col) in zip(ys, body_lines):
            ax.text(
                x + w / 2, yi, txt,
                ha="center", va="center", fontsize=body_fs, fontweight=fw,
                color=col, zorder=4,
            )

    def arrow(x1, y1, x2, y2, col="#2D3748", lw=1.6, ls="-"):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=6.0,head_width=3.6",
            color=col, linewidth=lw, linestyle=ls, zorder=5,
            mutation_scale=1.0,
        ))

    # Highlighted RoMAP-Seg dashed outer group container (stages 2 & 3)
    ax.add_patch(FancyBboxPatch(
        (2.74, 0.72), 5.66, 2.74,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="#F7FAFE", edgecolor=C["romap"], linewidth=1.3,
        linestyle="--", zorder=1,
    ))
    ax.text(
        5.57, 3.28, "RoMAP-Seg Core  (Zero-Backprop Test-Time Adapter)",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["romap"],
        zorder=4,
    )

    # Stage 1: Frozen Upstream Backbone
    draw_card(
        0.24, 1.00, 2.12, 2.12,
        "1. Frozen Backbone",
        [
            ("Prob. U-Net / Pionono /", "normal", C["ink"]),
            ("5× ResNet-34 Ensemble", "bold", C["ink"]),
            ("or any seg. foundation", "normal", "#4A5568"),
            ("───────────────", "normal", "#CBD5E0"),
            ("Outputs (no label y):", "bold", C["ink"]),
            ("p_mean, u_map, image I", "normal", C["romap"]),
        ],
        fc=C["box_bg"], ec=C["box_edge"], hc="#5A6778",
    )

    # Stage 2: Label-Free ROI Weighting & Basis
    draw_card(
        2.96, 0.96, 2.52, 2.16,
        "2. ROI Weight & Basis φ(x)",
        [
            ("Label-free ROI weight:", "bold", C["ink"]),
            ("w_roi = u_norm + 0.05·roi_bin", "normal", C["romap"]),
            ("3D: volume_level Σŵ ≈ 1", "normal", C["romap_bayes"]),
            ("───────────────", "normal", "#B8CBE0"),
            ("2D basis (4 params):", "bold", C["ink"]),
            ("[l, 1, w_soft·u_norm, w_soft·c_f]", "normal", C["ink"]),
            ("3D add (+2 params):", "bold", C["romap_bayes"]),
            ("[w_soft·z_signed, w_soft·z_cap]", "normal", C["romap_bayes"]),
        ],
        fc=C["hero_bg"], ec=C["romap"], hc=C["romap"],
    )

    # Stage 3: Strictly Convex Tempered-MAP
    draw_card(
        5.84, 0.96, 2.34, 2.16,
        "3. Convex Tempered-MAP",
        [
            ("Target clinician K scans", "bold", C["ink"]),
            ("(K = 1..5 slices / 3D vols)", "normal", "#4A5568"),
            ("───────────────", "normal", "#B8CBE0"),
            ("min_θ  Σ ŵ·BCE(y, σ(θᵀφ))", "bold", C["romap"]),
            ("+ ½(λ_a(a−1)² + λ_b b² + λ_v‖c‖²)", "normal", C["ink"]),
            ("Locked λ = (0.8, 0.2, 1.5)", "normal", "#4A5568"),
            ("Damped Newton (<12 iters)", "bold", C["ink"]),
            ("0.4–2.9 ms (2D)  |  ~106 ms (3D)", "normal", C["romap"]),
        ],
        fc=C["hero_bg"], ec=C["romap"], hc=C["romap"],
    )

    # Stage 4: Calibrated Personalized Output
    draw_card(
        8.76, 1.00, 2.00, 2.12,
        "4. Personalized Mask",
        [
            ("p_r(x) = σ(θ_rᵀ φ(x))", "bold", C["ink"]),
            ("───────────────", "normal", "#B8D8D8"),
            ("Zero-param decision (3D):", "bold", C["romap_bayes"]),
            ("Bayes E[Dice] τ* ≈ 0.41", "normal", C["romap_bayes"]),
            ("───────────────", "normal", "#B8D8D8"),
            ("U-ECE ↓ 3–4× vs FT", "bold", C["ink"]),
            ("EmpFPR: 32.2% → 19.6%", "normal", C["romap"]),
        ],
        fc=C["teal_bg"], ec=C["romap_bayes"], hc=C["romap_bayes"],
    )

    # Main flow arrows (straight horizontal along midline y=2.04)
    arrow(2.38, 2.04, 2.94, 2.04, col=C["ink"], lw=1.8)
    arrow(5.50, 2.04, 5.82, 2.04, col=C["romap"], lw=1.8)
    arrow(8.20, 2.04, 8.74, 2.04, col=C["romap_bayes"], lw=1.8)

    # Support input badge feeding bottom of Stage 3
    ax.add_patch(FancyBboxPatch(
        (5.96, 0.16), 2.10, 0.38,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor="#FFF8EE", edgecolor=C["lora"], linewidth=1.1, zorder=3,
    ))
    ax.text(
        7.01, 0.35, "Support masks {y_k}  (K = 1..5)",
        ha="center", va="center", fontsize=8.1, fontweight="bold", color="#8A4B08", zorder=4,
    )
    arrow(7.01, 0.56, 7.01, 0.94, col=C["lora"], lw=1.5)

    # Bottom takeaway strip
    ax.text(
        2.95, 0.35,
        "Zero label leakage: w_roi & φ(x) depend only on frozen outputs.",
        ha="center", va="center", fontsize=7.9, color="#4A5568", style="italic",
    )
    ax.text(
        9.76, 0.35,
        "Unique global optimum (strictly convex)",
        ha="center", va="center", fontsize=7.9, color="#4A5568", style="italic",
    )

    save_fig(fig, "fig1_method_architecture", run_alignment=False)


# ---------------------------------------------------------------------------
# Figure 2: 2D Main Benchmark, Latency–Dice–U-ECE Pareto, Cross-Backbone
# ---------------------------------------------------------------------------
def build_fig2_benchmark_pareto():
    fig = plt.figure(figsize=(11.4, 4.70))
    gs = GridSpec(1, 3, figure=fig, left=0.065, right=0.985, bottom=0.295, top=0.85, wspace=0.31)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    ks = np.array([1, 2, 3, 5])

    # Panel a: RIGA+ Cup 4-Fold Unseen [R5, R6]
    ax_a.axhline(81.37, color=C["ref"], ls=":", lw=1.1, label="Zero-shot (81.37%)")
    series_a = [
        ("RoMAP-2D (4p)",  [84.25, 85.05, 85.25, 85.39], [0.78, 0.35, 0.15, 0.13], C["romap"],   "o", "-",  2.2, 5),
        ("Fcomb-Full-FT",  [83.13, 84.75, 85.08, 85.21], [1.20, 0.48, 0.23, 0.16], C["fcomb"],   "s", "-",  1.6, 4),
        ("LoRA (r=4)",     [82.87, 84.23, 84.67, 85.01], [1.12, 0.55, 0.28, 0.21], C["lora"],    "^", "--", 1.4, 3),
        ("Pionono-MLE",    [83.47, 83.96, 84.12, 84.19], [1.04, 0.50, 0.22, 0.22], C["pionono"], "D", "-",  1.5, 3),
        ("Uniform-Platt",  [81.81, 82.23, 82.56, 83.11], [0.20, 0.15, 0.12, 0.13], C["platt"],   "v", "--", 1.3, 2),
        ("BitFit-FT",      [82.10, 82.30, 82.32, 82.32], [0.23, 0.06, 0.01, 0.01], C["bitfit"],  "<", ":",  1.2, 2),
        ("CM-Global-FT",   [82.13, 82.05, 82.00, 81.98], [0.33, 0.16, 0.10, 0.07], C["cm"],      ">", ":",  1.2, 1),
    ]
    for name, m, sd, col, mk, ls, lw, zo in series_a:
        m = np.array(m)
        sd = np.array(sd)
        ax_a.plot(ks, m, color=col, marker=mk, ls=ls, lw=lw, ms=4.8, label=name, zorder=zo)
        if name in ("RoMAP-2D (4p)", "Fcomb-Full-FT", "Pionono-MLE", "Uniform-Platt"):
            ax_a.fill_between(ks, m - sd, m + sd, color=col, alpha=0.11, zorder=0)

    ax_a.set_xticks(ks)
    ax_a.set_xlim(0.75, 5.25)
    ax_a.set_ylim(81.0, 86.2)
    ax_a.set_yticks([81, 82, 83, 84, 85, 86])
    ax_a.set_xlabel("Support samples K (slices)")
    ax_a.set_ylabel("Unseen Dice (%)")
    ax_a.set_title("RIGA+ Cup 4-Fold (Unseen R5, R6)", pad=9, fontweight="bold")
    ax_a.grid(axis="y", color="#E5E7EB", lw=0.6)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=7.0,
                columnspacing=0.9, handletextpad=0.4, labelspacing=0.35)
    add_panel_label(ax_a, "a")

    # Panel b: K=5 Pareto Frontier (Adapt Time ms vs Dice %, bubble = U-ECE)
    pareto_pts = [
        ("RoMAP-2D",       2.9,   85.39, 0.0513, C["romap"],   (9, -11),   "left"),
        ("B0_ROI",         2.1,   85.31, 0.0534, C["b0_roi"],  (-2, -20),  "center"),
        ("Uniform-Platt",  4.2,   83.11, 0.2275, C["platt"],   (12, -2),   "left"),
        ("CM-Global",      69.9,  81.98, 0.2578, C["cm"],      (0, -18),   "center"),
        ("BitFit",         92.0,  82.32, 0.2690, C["bitfit"],  (8, 19),    "center"),
        ("Pionono-MLE",    97.6,  84.19, 0.1956, C["pionono"], (-13, -6),  "right"),
        ("Fcomb-Full-FT",  123.8, 85.21, 0.1270, C["fcomb"],   (-11, 9),   "right"),
        ("LoRA (r=4)",     144.2, 85.01, 0.1562, C["lora"],    (-12, -16), "right"),
    ]
    for name, ms, dice, uece, col, (dx, dy), ha in pareto_pts:
        sz = 70 + 1100 * uece
        edge = C["ink"] if name == "RoMAP-2D" else "white"
        lw = 1.4 if name == "RoMAP-2D" else 0.7
        ax_b.scatter(ms, dice, s=sz, color=col, alpha=0.88, edgecolors=edge, linewidths=lw, zorder=4)
        lbl = f"{name}\n({uece:.3f})" if name in ("RoMAP-2D", "Fcomb-Full-FT", "Pionono-MLE") else name
        fw = "bold" if name == "RoMAP-2D" else "normal"
        ax_b.annotate(
            lbl, xy=(ms, dice), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va="center", fontsize=6.9, fontweight=fw, color=C["ink"], zorder=5,
        )

    ax_b.set_xscale("log")
    ax_b.set_xlim(1.05, 250)
    ax_b.set_ylim(81.1, 86.1)
    ax_b.set_xticks([1, 2, 5, 10, 50, 100, 200])
    ax_b.set_xticklabels(["1", "2", "5", "10", "50", "100", "200"])
    ax_b.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_b.set_yticks([82, 83, 84, 85, 86])
    ax_b.set_xlabel("Adaptation time per rater (ms, log)")
    ax_b.set_ylabel("Unseen Dice (%) at K = 5")
    ax_b.set_title("K = 5 Speed–Accuracy–Calibration", pad=9, fontweight="bold")
    ax_b.grid(True, which="major", color="#E5E7EB", lw=0.6)
    ax_b.text(
        0.04, 0.96, "Bubble area ~ U-ECE\n(smaller = better calibrated)",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=6.8, color="#4A5568",
    )
    add_panel_label(ax_b, "b")

    # Panel c: 5x ResNet-34 Deep Ensemble (cross-backbone plug-and-play)
    ax_c.axhline(81.86, color=C["ref"], ls=":", lw=1.1, label="Zero-shot Ens. (81.86%)")
    series_c = [
        ("RoMAP-2D (4p)", [83.16, 83.84, 84.14, 84.50], [0.42, 0.36, 0.28, 0.23], C["romap"], "o", "-",  2.2, 5),
        ("Ens-Head-FT",   [83.44, 84.38, 84.45, 84.48], [2.17, 0.46, 0.26, 0.23], C["fcomb"], "s", "-",  1.6, 4),
        ("Uniform-Platt", [81.96, 82.08, 82.19, 82.40], [0.04, 0.05, 0.06, 0.08], C["platt"], "v", "--", 1.3, 3),
        ("CM-Global-FT",  [82.02, 82.00, 81.99, 81.98], [0.07, 0.04, 0.03, 0.02], C["cm"],    ">", ":",  1.2, 2),
    ]
    for name, m, sd, col, mk, ls, lw, zo in series_c:
        m = np.array(m)
        sd = np.array(sd)
        ax_c.plot(ks, m, color=col, marker=mk, ls=ls, lw=lw, ms=4.8, label=name, zorder=zo)
        if name in ("RoMAP-2D (4p)", "Ens-Head-FT"):
            ax_c.fill_between(ks, m - sd, m + sd, color=col, alpha=0.12, zorder=0)

    ax_c.annotate(
        "K=5: 1.4 ms vs 314.6 ms\nU-ECE 0.056 vs 0.062",
        xy=(5.0, 84.50), xytext=(2.85, 82.92),
        arrowprops=dict(arrowstyle="->", color=C["romap"], lw=0.9),
        fontsize=6.9, color=C["romap"], fontweight="bold", ha="center",
    )
    ax_c.set_xticks(ks)
    ax_c.set_xlim(0.75, 5.25)
    ax_c.set_ylim(81.0, 86.2)
    ax_c.set_yticks([81, 82, 83, 84, 85, 86])
    ax_c.set_xlabel("Support samples K (slices)")
    ax_c.set_ylabel("Unseen Dice (%)")
    ax_c.set_title("5× ResNet-34 Deep Ensemble", pad=9, fontweight="bold")
    ax_c.grid(axis="y", color="#E5E7EB", lw=0.6)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=7.0,
                columnspacing=0.9, handletextpad=0.4, labelspacing=0.35)
    add_panel_label(ax_c, "c")

    save_fig(fig, "fig2_2d_benchmark_pareto_backbone")


# ---------------------------------------------------------------------------
# Figure 3: Mechanism Ablation, Prior Sensitivity, Physical Interpretability
# ---------------------------------------------------------------------------
def build_fig3_mechanism():
    fig = plt.figure(figsize=(11.4, 4.30))
    gs = GridSpec(1, 3, figure=fig, left=0.065, right=0.985, bottom=0.265, top=0.85, wspace=0.31)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel a: w_roi weighting & basis ablation at K=5 (Dice & NSD@2px)
    cats = ["Dice (%)", "NSD@2px (%)"]
    x = np.arange(len(cats))
    w = 0.25
    vals = [
        ("UniformW (no w_roi)", [83.20, 61.26], [0.13, 0.0], C["bitfit"]),
        ("B0_ROI (2 params)",   [85.31, 70.74], [0.14, 0.0], C["b0_roi"]),
        ("RoMAP-2D (4 params)", [85.39, 70.91], [0.13, 0.0], C["romap"]),
    ]
    for i, (lbl, v, sd, col) in enumerate(vals):
        bars = ax_a.bar(x + (i - 1) * w, v, width=w, color=col, edgecolor="white", lw=0.6,
                        label=lbl, zorder=3)
        if sd[0] > 0:
            ax_a.errorbar(x[0] + (i - 1) * w, v[0], yerr=sd[0], fmt="none", ecolor=C["ink"],
                          elinewidth=1.0, capsize=2.8, zorder=4)

    # Highlight gains driven by w_roi
    ax_a.annotate("+2.19%", xy=(0.0, 85.6), xytext=(0.0, 88.2),
                  ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C["romap"],
                  arrowprops=dict(arrowstyle="-", color=C["romap"], lw=0.9))
    ax_a.annotate("+9.65%", xy=(1.0, 71.1), xytext=(1.0, 75.5),
                  ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C["romap"],
                  arrowprops=dict(arrowstyle="-", color=C["romap"], lw=0.9))
    ax_a.text(0.5, 0.94, "U-ECE: 0.225 → 0.051 (4.4×↓)",
              transform=ax_a.transAxes, ha="center", va="top", fontsize=7.2, color="#4A5568")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cats)
    ax_a.set_ylim(50, 96)
    ax_a.set_yticks([50, 60, 70, 80, 90])
    ax_a.set_ylabel("Score (%) at K = 5")
    ax_a.set_title("ROI Weighting & Basis Ablation", pad=9, fontweight="bold")
    ax_a.grid(axis="y", color="#E5E7EB", lw=0.6, zorder=0)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=7.2,
                handletextpad=0.5, labelspacing=0.25)
    add_panel_label(ax_a, "a")

    # Panel b: 12x Prior Sensitivity Plateau (Exp 1B, λ_v)
    lvs = np.array([0.5, 1.0, 1.5, 3.0, 6.0])
    curves = [
        ("K = 5", [85.43, 85.41, 85.39, 85.36, 85.34], [0.13, 0.13, 0.13, 0.13, 0.13], C["romap"], "o"),
        ("K = 3", [85.29, 85.26, 85.25, 85.22, 85.20], [0.16, 0.16, 0.15, 0.15, 0.15], C["b0_roi"], "s"),
        ("K = 1", [84.33, 84.27, 84.24, 84.21, 84.19], [0.77, 0.77, 0.78, 0.78, 0.79], C["romap_bayes"], "^"),
    ]
    ax_b.axvline(1.5, color=C["fcomb"], ls="--", lw=1.2, zorder=1)
    ax_b.text(1.56, 83.22, "Locked λ_v = 1.5\n(val only)", fontsize=6.9, color=C["fcomb"], va="bottom")

    for lbl, m, sd, col, mk in curves:
        m = np.array(m)
        sd = np.array(sd)
        ax_b.plot(lvs, m, color=col, marker=mk, lw=1.8, ms=4.8, label=lbl, zorder=3)
        ax_b.fill_between(lvs, m - sd, m + sd, color=col, alpha=0.11, zorder=0)

    ax_b.text(0.96, 0.94, "ΔDice ≤ 0.14%\nacross 12× range",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=7.2,
              fontweight="bold", color=C["ink"])
    ax_b.set_xscale("log")
    ax_b.set_xticks(lvs)
    ax_b.set_xticklabels(["0.5", "1.0", "1.5", "3.0", "6.0"])
    ax_b.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_b.tick_params(axis="x", which="minor", length=0)
    ax_b.set_ylim(83.0, 86.0)
    ax_b.set_yticks([83, 84, 85, 86])
    ax_b.set_xlabel("Prior weight λ_v (log scale)")
    ax_b.set_ylabel("Unseen Dice (%)")
    ax_b.set_title("Prior Sensitivity Plateau (12×)", pad=9, fontweight="bold")
    ax_b.grid(axis="y", color="#E5E7EB", lw=0.6)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.4,
                columnspacing=0.9, handletextpad=0.4)
    add_panel_label(ax_b, "b")

    # Panel c: Physical Interpretability (GT Area vs Bias b)
    raters = [
        ("R1", 784.8,  -0.528, 0.112, True,  (-16, 8)),
        ("R2", 825.5,  -0.112, 0.162, True,  (10, -8)),
        ("R3", 731.1,  -0.763, 0.091, True,  (-17, 7)),
        ("R4", 1039.1, +1.790, 0.161, True,  (-10, -14)),
        ("R5", 661.6,  -1.448, 0.101, False, (10, -12)),
        ("R6", 651.0,  -1.389, 0.160, False, (10, 10)),
    ]
    areas = np.array([r[1] for r in raters])
    bs = np.array([r[2] for r in raters])
    slope, intercept = np.polyfit(areas, bs, 1)
    x_line = np.linspace(620, 1070, 50)
    ax_c.plot(x_line, slope * x_line + intercept, color=C["ink"], ls="--", lw=1.1, alpha=0.75, zorder=1)

    for name, a, b, bsd, seen, (dx, dy) in raters:
        col = C["romap"] if seen else C["fcomb"]
        fc = col if seen else "white"
        ax_c.errorbar(a, b, yerr=bsd, fmt="o", ms=6.2, color=col, mfc=fc, mec=col,
                      mew=1.5, elinewidth=1.0, capsize=2.8, zorder=4)
        ax_c.annotate(name, xy=(a, b), xytext=(dx, dy), textcoords="offset points",
                      ha="center", va="center", fontsize=8.0, fontweight="bold", color=col)

    # Dummy handles for legend
    ax_c.plot([], [], "o", color=C["romap"], mfc=C["romap"], ms=5.8, label="Seen (R1–R4)")
    ax_c.plot([], [], "o", color=C["fcomb"], mfc="white", mec=C["fcomb"], mew=1.5, ms=5.8, label="Unseen (R5–R6)")
    ax_c.text(0.05, 0.94, "Pearson r = +0.9967\n(area vs. bias b)",
              transform=ax_c.transAxes, ha="left", va="top", fontsize=7.6,
              fontweight="bold", color=C["romap"])

    ax_c.set_xlim(610, 1085)
    ax_c.set_ylim(-2.0, 2.35)
    ax_c.set_xticks([650, 750, 850, 950, 1050])
    ax_c.set_yticks([-2, -1, 0, 1, 2])
    ax_c.set_xlabel("Mean GT optic cup area (px)")
    ax_c.set_ylabel("Fitted bias parameter b")
    ax_c.set_title("Physical Interpretability (R1–R6)", pad=9, fontweight="bold")
    ax_c.grid(True, color="#E5E7EB", lw=0.6)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.4,
                columnspacing=0.9, handletextpad=0.4)
    add_panel_label(ax_c, "c")

    save_fig(fig, "fig3_mechanism_robustness_interpretability")


# ---------------------------------------------------------------------------
# Figure 4: Cross-Rater Swap Specificity Audit (RIGA+ 6x6 & NPC-170 4x4)
# ---------------------------------------------------------------------------
def build_fig4_swap_audit():
    fig = plt.figure(figsize=(11.6, 4.15))
    gs = GridSpec(1, 3, figure=fig, left=0.06, right=0.945, bottom=0.23, top=0.83, wspace=0.39)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel a: RIGA+ Holdout [R4, R6] K=5 6x6 Swap Matrix (RoMAP-2D)
    mat_riga = np.array([
        [88.55, 87.31, 84.42, 83.11, 83.84, 82.01],
        [88.45, 87.40, 84.05, 84.24, 82.96, 81.21],
        [87.06, 85.36, 84.60, 78.36, 85.98, 84.22],
        [86.23, 86.27, 81.02, 88.46, 77.59, 76.22],
        [85.67, 83.76, 84.10, 75.71, 86.39, 84.68],
        [84.19, 82.22, 83.44, 73.41, 86.39, 84.77],
    ])
    r_labels = ["R1", "R2", "R3", "R4*", "R5", "R6*"]
    cmap_a = plt.get_cmap("YlGnBu")
    norm_a = mpl.colors.Normalize(vmin=73.0, vmax=89.0)
    im_a = ax_a.imshow(mat_riga, cmap=cmap_a, norm=norm_a, aspect="auto")
    for (i, j), v in np.ndenumerate(mat_riga):
        col = "white" if is_dark(cmap_a(norm_a(v))) else C["ink"]
        fw = "bold" if i == j else "normal"
        ax_a.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.8, color=col, fontweight=fw)
    # Outline diagonal cells for visual clarity
    for k in range(6):
        ax_a.add_patch(Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, edgecolor="#1E242B", lw=1.0))

    ax_a.set_xticks(range(6))
    ax_a.set_xticklabels(r_labels)
    ax_a.set_yticks(range(6))
    ax_a.set_yticklabels([f"θ_{r}" for r in r_labels])
    ax_a.set_xlabel("Evaluated GT rater (* unseen)")
    ax_a.set_ylabel("Fitted rater θ")
    ax_a.set_title("RIGA+ 6×6 Swap (RoMAP-2D, K=5)", pad=9, fontweight="bold")
    ax_a.text(0.5, -0.23, "Δ_swap(R4,R6) = +11.80%  |  diag−off = +3.58%",
              transform=ax_a.transAxes, ha="center", va="top", fontsize=7.2,
              fontweight="bold", color=C["romap"])
    for sp in ax_a.spines.values():
        sp.set_visible(True)
        sp.set_color("#CBD5E0")
    pos_a = ax_a.get_position()
    cax_a = fig.add_axes([pos_a.x1 + 0.008, pos_a.y0, 0.011, pos_a.height])
    cb_a = fig.colorbar(im_a, cax=cax_a)
    cb_a.set_ticks([74, 79, 84, 89])
    cb_a.ax.tick_params(labelsize=7.0, length=2)
    cb_a.set_label("Dice (%)", fontsize=7.5, labelpad=2)
    add_panel_label(ax_a, "a", x_offset_pt=-28)

    # Panel b: Swap Specificity Comparison (matched K=5 pairs)
    cats = ["Default\nΔ_swap(R5,R6)", "Holdout\nΔ_swap(R4,R6)", "Holdout\ndiag−offdiag"]
    x = np.arange(len(cats))
    w = 0.34
    v_romap = [0.035, 11.802, 3.580]
    v_fcomb = [0.027, 9.994, 3.086]

    b1 = ax_b.bar(x - w / 2, v_romap, width=w, color=C["romap"], label="RoMAP-2D (K=5)", zorder=3)
    b2 = ax_b.bar(x + w / 2, v_fcomb, width=w, color=C["fcomb"], label="Fcomb-Full-FT (K=5)", zorder=3)
    for bar in b1:
        h = bar.get_height()
        ax_b.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}%",
                  ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C["romap"])
    for bar in b2:
        h = bar.get_height()
        ax_b.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}%",
                  ha="center", va="bottom", fontsize=7.0, color=C["fcomb"])

    ax_b.text(0.04, 0.95, "RoMAP-2D Full (N=478):\nΔ_swap(R4,R6) = +13.79%",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=6.9,
              color=C["romap"], fontweight="bold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(cats, fontsize=7.6)
    ax_b.set_ylim(0, 15.8)
    ax_b.set_yticks([0, 3, 6, 9, 12, 15])
    ax_b.set_ylabel("Swap specificity (%)")
    ax_b.set_title("Protocol & Method Specificity (K=5)", pad=9, fontweight="bold")
    ax_b.grid(axis="y", color="#E5E7EB", lw=0.6, zorder=0)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=7.3,
                handletextpad=0.5, labelspacing=0.25)
    add_panel_label(ax_b, "b")

    # Panel c: NPC-170 Real Clinicians 4x4 Swap Matrix (RoMAP-3D t=0.5, Full=15)
    mat_npc = np.array([
        [80.91, 76.15, 74.84, 75.57],
        [78.89, 76.18, 74.31, 73.71],
        [77.41, 74.38, 75.40, 72.73],
        [80.30, 75.58, 74.54, 75.78],
    ])
    doc_labels = ["a1", "a2", "a3", "a4"]
    cmap_c = plt.get_cmap("YlGnBu")
    norm_c = mpl.colors.Normalize(vmin=72.5, vmax=81.2)
    im_c = ax_c.imshow(mat_npc, cmap=cmap_c, norm=norm_c, aspect="auto")
    for (i, j), v in np.ndenumerate(mat_npc):
        col = "white" if is_dark(cmap_c(norm_c(v))) else C["ink"]
        fw = "bold" if i == j else "normal"
        ax_c.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.0, color=col, fontweight=fw)
    for k in range(4):
        ax_c.add_patch(Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, edgecolor="#1E242B", lw=1.1))

    ax_c.set_xticks(range(4))
    ax_c.set_xticklabels(doc_labels)
    ax_c.set_yticks(range(4))
    ax_c.set_yticklabels([f"θ_{d}" for d in doc_labels])
    ax_c.set_xlabel("Evaluated real clinician")
    ax_c.set_ylabel("Fitted clinician θ")
    ax_c.set_title("NPC-170 4×4 Swap (RoMAP-3D, Full)", pad=9, fontweight="bold")
    ax_c.text(0.5, -0.23, "diag−off = +1.37%  |  Δ(a1,a3)=+2.03%, (a3,a4)=+1.95%",
              transform=ax_c.transAxes, ha="center", va="top", fontsize=6.7,
              fontweight="bold", color=C["romap"])
    for sp in ax_c.spines.values():
        sp.set_visible(True)
        sp.set_color("#CBD5E0")
    pos_c = ax_c.get_position()
    cax_c = fig.add_axes([pos_c.x1 + 0.008, pos_c.y0, 0.011, pos_c.height])
    cb_c = fig.colorbar(im_c, cax=cax_c)
    cb_c.set_ticks([73, 75, 77, 79, 81])
    cb_c.ax.tick_params(labelsize=7.0, length=2)
    cb_c.set_label("3D Dice (%)", fontsize=7.5, labelpad=2)
    add_panel_label(ax_c, "c", x_offset_pt=-28)

    save_fig(
        fig,
        "fig4_swap_specificity_audit",
        align_kwargs={
            "exclude_axes": [cax_a, cax_c],
            "row_groups": [["a", "b", "c"]],
        },
    )


# ---------------------------------------------------------------------------
# Figure 5: NPC-170 3D Clinical MRI Results & Empty-Slice Safety
# ---------------------------------------------------------------------------
def build_fig5_npc170():
    fig = plt.figure(figsize=(11.4, 4.65))
    gs = GridSpec(1, 3, figure=fig, left=0.065, right=0.985, bottom=0.295, top=0.85, wspace=0.32)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    ks = np.array([1, 2, 3, 5])

    # Panel a: 120-patient 4-Fold LORO 3D-Dice curves
    ax_a.axhline(75.48, color=C["ref"], ls=":", lw=1.1, label="Zero-shot Unseen (75.48%)")
    series_a = [
        ("RoMAP-3D (Bayes)", [75.22, 75.55, 75.56, 75.66], [0.29, 0.24, 0.35, 0.28], C["romap_bayes"], "o", "-",  2.2, 6),
        ("RoMAP-3D (t=0.5)", [74.89, 75.14, 74.77, 75.37], [0.54, 0.42, 0.47, 0.30], C["romap"],       "s", "-",  2.0, 5),
        ("Uniform-Platt",    [75.34, 75.31, 75.27, 75.23], [0.11, 0.08, 0.12, 0.06], C["platt"],       "v", "--", 1.3, 4),
        ("Fcomb-Full-FT",    [73.97, 74.69, 74.53, 74.89], [0.90, 0.54, 0.56, 0.35], C["fcomb"],       "D", "-",  1.5, 3),
        ("RoMAP-2D (4p)",    [74.61, 74.83, 74.43, 74.68], [0.44, 0.35, 0.42, 0.30], C["b0_roi"],      "^", "--", 1.4, 2),
        ("B0_ROI (2p)",      [74.66, 74.85, 74.45, 74.63], [0.41, 0.34, 0.41, 0.30], C["bitfit"],      "<", ":",  1.2, 1),
    ]
    for name, m, sd, col, mk, ls, lw, zo in series_a:
        m = np.array(m)
        sd = np.array(sd)
        ax_a.plot(ks, m, color=col, marker=mk, ls=ls, lw=lw, ms=4.6, label=name, zorder=zo)
        if name in ("RoMAP-3D (Bayes)", "Fcomb-Full-FT"):
            ax_a.fill_between(ks, m - sd, m + sd, color=col, alpha=0.12, zorder=0)

    ax_a.set_xticks(ks)
    ax_a.set_xlim(0.75, 5.25)
    ax_a.set_ylim(73.1, 76.2)
    ax_a.set_yticks([73, 74, 75, 76])
    ax_a.set_xlabel("Support 3D patients K")
    ax_a.set_ylabel("Unseen 3D Dice (%)")
    ax_a.set_title("NPC-170 4-Fold LORO (N = 120)", pad=9, fontweight="bold")
    ax_a.grid(axis="y", color="#E5E7EB", lw=0.6)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=6.9,
                columnspacing=0.8, handletextpad=0.4, labelspacing=0.32)
    add_panel_label(ax_a, "a")

    # Panel b: Empty-Slice Safety (EmpFPR) vs Uncertainty Calibration (U-ECE) at K=5
    pts_b = [
        ("RoMAP-3D (t=0.5)", 19.6, 0.0769, C["romap"],       (0, -18),   "left"),
        ("B0_ROI",           21.1, 0.0798, C["bitfit"],      (0, 15),    "center"),
        ("RoMAP-2D",         22.8, 0.0793, C["b0_roi"],      (14, 19),   "left"),
        ("Fcomb-Full-FT",    25.3, 0.2970, C["fcomb"],       (0, -16),   "center"),
        ("RoMAP-3D (Bayes)", 31.3, 0.0769, C["romap_bayes"], (0, -18),   "center"),
        ("Uniform-Platt",    32.6, 0.0996, C["platt"],       (-10, -1),  "right"),
        ("0-shot Cons.",     32.2, 0.1146, C["ref"],         (-6, 13),   "right"),
    ]
    for name, fpr, uece, col, (dx, dy), ha in pts_b:
        is_hero = "RoMAP-3D" in name
        mk = "o" if name != "0-shot Cons." else "X"
        ax_b.scatter(fpr, uece, s=110 if is_hero else 62, color=col, marker=mk,
                     edgecolors=C["ink"] if is_hero else "white", linewidths=1.2 if is_hero else 0.7, zorder=4)
        if name == "RoMAP-2D":
            ax_b.annotate(
                name, xy=(fpr, uece), xytext=(24.4, 0.125),
                arrowprops=dict(arrowstyle="-", color=C["b0_roi"], lw=0.75),
                ha="left", va="center", fontsize=6.8, color=C["ink"], zorder=5,
            )
        else:
            ax_b.annotate(
                name, xy=(fpr, uece), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va="center", fontsize=6.8,
                fontweight="bold" if is_hero else "normal", color=C["ink"], zorder=5,
            )

    ax_b.annotate(
        "Safer & better\ncalibrated",
        xy=(18.4, 0.050), xytext=(21.8, 0.195),
        arrowprops=dict(arrowstyle="->", color=C["romap"], lw=1.0),
        fontsize=7.2, fontweight="bold", color=C["romap"], ha="center",
    )
    ax_b.set_xlim(17.2, 34.8)
    ax_b.set_ylim(0.03, 0.33)
    ax_b.set_xticks([18, 22, 26, 30, 34])
    ax_b.set_yticks([0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    ax_b.set_xlabel("Empty-slice FPR (%) at K = 5  (↓)")
    ax_b.set_ylabel("Uncertain-region U-ECE  (↓)")
    ax_b.set_title("Safety vs Calibration (K = 5)", pad=9, fontweight="bold")
    ax_b.grid(True, color="#E5E7EB", lw=0.6)
    add_panel_label(ax_b, "b")

    # Panel c: Real-Clinician 3D Swap Specificity (diag - offdiag %)
    methods = ["Fcomb-\nFull-FT", "RoMAP-2D\n(4p)", "RoMAP-3D\n(Bayes)", "RoMAP-3D\n(t=0.5)"]
    x = np.arange(len(methods))
    w = 0.34
    k5_vals = [0.073, 0.091, 0.656, 0.742]
    full_vals = [-0.010, 0.224, 1.048, 1.367]

    b1 = ax_c.bar(x - w / 2, k5_vals, width=w, color=C["b0_roi"], label="K = 5 patients", zorder=3)
    b2 = ax_c.bar(x + w / 2, full_vals, width=w, color=C["romap"], label="Full = 15 patients", zorder=3)
    ax_c.axhline(0.0, color=C["ink"], lw=0.9, zorder=2)

    # Annotate key contrast values cleanly
    ax_c.text(x[0] + w / 2, -0.04, "-0.01%", ha="center", va="top", fontsize=6.9, color=C["fcomb"], fontweight="bold")
    ax_c.text(x[2] + w / 2, 1.048 + 0.04, "+1.05%", ha="center", va="bottom", fontsize=7.0, color=C["romap"])
    ax_c.text(x[3] - w / 2, 0.742 + 0.04, "+0.74%", ha="center", va="bottom", fontsize=7.0, color=C["b0_roi"], fontweight="bold")
    ax_c.text(x[3] + w / 2, 1.367 + 0.04, "+1.37%", ha="center", va="bottom", fontsize=7.2, color=C["romap"], fontweight="bold")

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(methods, fontsize=7.5)
    ax_c.set_ylim(-0.22, 1.62)
    ax_c.set_yticks([0.0, 0.4, 0.8, 1.2, 1.6])
    ax_c.set_ylabel("4×4 diag − off-diag Dice (%)")
    ax_c.set_title("Real-Clinician Specificity (N = 120)", pad=9, fontweight="bold")
    ax_c.grid(axis="y", color="#E5E7EB", lw=0.6, zorder=0)
    ax_c.legend(loc="upper left", fontsize=7.3, handletextpad=0.5)
    add_panel_label(ax_c, "c")

    save_fig(fig, "fig5_npc170_3d_clinical_mri")


def main():
    build_fig1_architecture()
    build_fig2_benchmark_pareto()
    build_fig3_mechanism()
    build_fig4_swap_audit()
    build_fig5_npc170()
    print("All 5 figures generated cleanly.")


if __name__ == "__main__":
    main()
