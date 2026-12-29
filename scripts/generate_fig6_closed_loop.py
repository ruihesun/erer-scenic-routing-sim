#!/usr/bin/env python3
"""Generate publication-grade Figure 6: Closed-loop DES outcomes & compliance sweep (R=40 CRN).

Strictly reads results/m3_revision_experiments_summary.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
PROJ = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJ / ".matplotlib"))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = PROJ
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PAL = {
    "teal": "#4E7685",
    "teal_soft": "#C3D8D6",
    "teal_dark": "#2E5463",
    "slate": "#6F86A6",
    "slate_soft": "#DCE5F0",
    "mauve": "#956A6E",
    "mauve_soft": "#E7DCE3",
    "apricot": "#9B6D57",
    "apricot_soft": "#F2DFD3",
    "mist": "#555D65",
    "mist_soft": "#E5EAEF",
    "ink": "#20252B",
    "muted": "#555D65",
    "grid": "#D7DEE6",
}


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 8.4,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.9,
            "axes.edgecolor": "#8C96A0",
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def main() -> None:
    set_style()
    summary = json.loads((ROOT / "results" / "m3_revision_experiments_summary.json").read_text(encoding="utf-8"))
    reg_data = summary["A1_A2_main_and_ablation_r40"]
    comp_data = summary["A3_compliance_sweep_r40"]

    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.85), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.34})

    ax = axes[0]
    regimes = [
        ("Normal", "Normal"),
        ("Peak", "Peak"),
        ("Upper-surge", "Upper\nsurge"),
        ("Southern-surge", "Southern\nsurge"),
    ]
    pol_specs = [
        ("Shortest-distance", "Shortest-distance", PAL["mist_soft"], PAL["mist"]),
        ("Current-state", "Current-state", PAL["apricot_soft"], PAL["apricot"]),
        ("Det. prediction", "Det. prediction", PAL["mauve_soft"], PAL["mauve"]),
        ("ERER-Exp", "ERER-Exp", PAL["slate_soft"], PAL["slate"]),
        ("ERER-Joint", "ERER-Joint", PAL["teal_soft"], PAL["teal"]),
        ("ERER-Joint (Top-3 split)", "ERER-Joint Top-3", PAL["teal"], PAL["teal_dark"]),
    ]
    x = np.arange(len(regimes))
    w = 0.135
    offsets = np.linspace(-2.5 * w, 2.5 * w, len(pol_specs))

    for (pkey, plbl, fc, ec), dx in zip(pol_specs, offsets):
        means = [reg_data[r][pkey]["overload_visitor_min"]["mean"] / 1e3 for r, _ in regimes]
        cis = [reg_data[r][pkey]["overload_visitor_min"]["ci95"] / 1e3 for r, _ in regimes]
        ax.bar(
            x + dx,
            means,
            w,
            yerr=cis,
            facecolor=fc,
            edgecolor=ec,
            lw=0.90,
            capsize=1.5,
            error_kw={"ecolor": ec, "lw": 0.80},
            label=plbl,
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in regimes], fontsize=7.8)
    ax.set_ylabel(r"Overload visitor-min ($\times 10^{3}$)", fontsize=9.0)
    ax.set_ylim(0, 198)
    ax.grid(axis="y", color=PAL["grid"], lw=0.6, zorder=0)
    ax.text(-0.20, 1.04, "A", transform=ax.transAxes, fontsize=10.0, fontweight="bold", color=PAL["ink"])

    ax = axes[1]
    p_vals = [0.00, 0.25, 0.50, 0.75, 1.00]
    p_pcts = [0, 25, 50, 75, 100]
    line_specs = [
        ("Shortest-distance", PAL["mist"], PAL["mist_soft"], "^", ":", 2),
        ("Current-state", PAL["apricot"], PAL["apricot_soft"], "D", "-.", 2),
        ("Det. prediction", PAL["mauve"], PAL["mauve_soft"], "s", "--", 3),
        ("ERER-Exp", PAL["slate"], PAL["slate_soft"], "v", "-", 3),
        ("ERER-Joint", PAL["teal"], PAL["teal_soft"], "o", "-", 4),
        ("ERER-Joint (Top-3 split)", PAL["teal_dark"], PAL["teal"], "P", "-", 5),
    ]
    for pkey, ec, fc, mk, ls, z in line_specs:
        ys = np.array([comp_data[f"p={p:.2f}"][pkey]["overload_visitor_min"]["mean"] / 1e3 for p in p_vals])
        cis = np.array([comp_data[f"p={p:.2f}"][pkey]["overload_visitor_min"]["ci95"] / 1e3 for p in p_vals])
        ax.fill_between(p_pcts, ys - cis, ys + cis, facecolor=fc, edgecolor="none", alpha=0.35 if z >= 3 else 0.22, zorder=z - 1)
        ax.plot(
            p_pcts,
            ys,
            color=ec,
            marker=mk,
            ls=ls,
            lw=1.65 if pkey in ("ERER-Joint (Top-3 split)", "Det. prediction") else 1.25,
            markersize=4.8 if "Top-3" in pkey else 4.2,
            markerfacecolor=fc,
            markeredgecolor=ec,
            markeredgewidth=1.05,
            zorder=z + 1,
        )

    ax.set_xticks(p_pcts)
    ax.set_xticklabels([f"{p}%" for p in p_pcts], fontsize=7.8)
    ax.set_xlabel("Visitor compliance rate (%)", fontsize=8.8)
    ax.set_ylabel(r"Overload visitor-min ($\times 10^{3}$)", fontsize=9.0)
    ax.set_xlim(-4, 104)
    ax.set_ylim(45, 212)
    ax.grid(axis="y", color=PAL["grid"], lw=0.6, zorder=0)
    ax.text(-0.20, 1.04, "B", transform=ax.transAxes, fontsize=10.0, fontweight="bold", color=PAL["ink"])

    handles = [
        Line2D([0], [0], color=PAL["mist"], marker="^", ls=":", lw=1.3, markersize=4.6, markerfacecolor=PAL["mist_soft"], markeredgecolor=PAL["mist"], label="Shortest-distance"),
        Line2D([0], [0], color=PAL["apricot"], marker="D", ls="-.", lw=1.3, markersize=4.2, markerfacecolor=PAL["apricot_soft"], markeredgecolor=PAL["apricot"], label="Current-state"),
        Line2D([0], [0], color=PAL["mauve"], marker="s", ls="--", lw=1.55, markersize=4.5, markerfacecolor=PAL["mauve_soft"], markeredgecolor=PAL["mauve"], label="Det. prediction"),
        Line2D([0], [0], color=PAL["slate"], marker="v", ls="-", lw=1.35, markersize=4.6, markerfacecolor=PAL["slate_soft"], markeredgecolor=PAL["slate"], label="ERER-Exp"),
        Line2D([0], [0], color=PAL["teal"], marker="o", ls="-", lw=1.55, markersize=4.6, markerfacecolor=PAL["teal_soft"], markeredgecolor=PAL["teal"], label="ERER-Joint"),
        Line2D([0], [0], color=PAL["teal_dark"], marker="P", ls="-", lw=1.65, markersize=4.8, markerfacecolor=PAL["teal"], markeredgecolor=PAL["teal_dark"], label="ERER-Joint Top-3"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=6,
        frameon=False,
        columnspacing=0.65,
        handlelength=1.35,
        handletextpad=0.30,
        fontsize=7.15,
    )

    pdf_path = FIG_DIR / "fig6_closed_loop_simulation.pdf"
    png_path = FIG_DIR / "fig6_closed_loop_simulation.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
