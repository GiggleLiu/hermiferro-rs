#!/usr/bin/env python3
"""Generate the two-panel vector SVG figure for docs/status_report.typ."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "docs" / "data" / "benchmarks.json"
OUT_SVG = ROOT / "docs" / "status_fig.svg"

# Palette matching docs/status_report.typ (slate / royal blue / emerald / amber)
COL_BLUE = "#1d4ed8"
COL_GREEN = "#059669"
COL_GREEN_BAR = "#10b981"
COL_AMBER = "#d97706"
COL_INK = "#0f172a"
COL_MUTED = "#475569"
COL_GRID = "#e2e8f0"
COL_SPINE = "#94a3b8"


def main() -> int:
    if not DATA_PATH.is_file():
        print(f"error: missing {DATA_PATH}", file=sys.stderr)
        return 1
    bench = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "DejaVu Sans", "Arial"],
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "axes.edgecolor": COL_SPINE,
            "axes.linewidth": 0.75,
            "axes.labelcolor": COL_INK,
            "xtick.color": COL_MUTED,
            "ytick.color": COL_INK,
            "text.color": COL_INK,
            "svg.fonttype": "path",
        }
    )

    hubbard = bench["paired_mosek"]
    pauli_c = bench["paired_pauli_complex"]
    pauli_r = bench["paired_pauli_real"]

    p_xyz_cur = next(r for r in pauli_c if r["case"] == "pauli-xyz8-full")["speedup_opt"]
    p8_cur = next(r for r in pauli_r if r["case"] == "pauli-8-full")["speedup_ipm"]
    p12_cur = next(r for r in pauli_r if r["case"] == "pauli-12-full")["speedup_ipm"]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(7.4, 2.35),
        gridspec_kw={"width_ratios": [1.0, 1.42], "wspace": 0.44},
    )

    # ------------------------------------------------------------------
    # Panel (a): Progression on the 3 hardest dense models across 3 git stages
    # ------------------------------------------------------------------
    stages = [0, 1, 2]
    stage_labels = [
        "Direct colmat\n(fa4ead6)\n7/10 wins",
        "Native IPM\n(67422f6)\n9/10 wins",
        "Unified IPM\n(current)\n10/10 wins",
    ]
    # Exact verified paired optimizer speedup ratios (MOSEK / native IPM) from git history
    s_xyz8 = [0.993, 1.029, p_xyz_cur]
    s_p8 = [0.930, 1.016, p8_cur]
    s_p12 = [0.819, 0.882, p12_cur]

    ax1.axhline(1.0, color=COL_GREEN, linestyle="--", linewidth=1.05, zorder=2)
    ax1.axhspan(1.0, 1.56, color="#ecfdf5", alpha=0.55, zorder=0)

    ax1.plot(
        stages,
        s_xyz8,
        color=COL_BLUE,
        marker="o",
        markersize=5.0,
        linewidth=1.7,
        label="pauli-xyz8-full",
        zorder=4,
    )
    ax1.plot(
        stages,
        s_p8,
        color=COL_AMBER,
        marker="s",
        markersize=4.7,
        linewidth=1.6,
        label="pauli-8-full",
        zorder=4,
    )
    ax1.plot(
        stages,
        s_p12,
        color=COL_INK,
        marker="^",
        markersize=5.2,
        linewidth=1.7,
        label="pauli-12-full",
        zorder=5,
    )

    # Direct endpoint value labels (sorted top-to-bottom for zero overlap)
    ax1.text(2.07, s_p12[-1] + 0.025, f"{s_p12[-1]:.2f}x", va="center", ha="left", fontsize=7.2, fontweight="bold", color=COL_INK)
    ax1.text(2.07, s_xyz8[-1], f"{s_xyz8[-1]:.2f}x", va="center", ha="left", fontsize=7.2, fontweight="bold", color=COL_BLUE)
    ax1.text(2.07, s_p8[-1] - 0.025, f"{s_p8[-1]:.2f}x", va="center", ha="left", fontsize=7.2, fontweight="bold", color=COL_AMBER)

    # Start labels
    ax1.text(-0.08, s_p12[0] - 0.025, f"{s_p12[0]:.2f}x", va="top", ha="left", fontsize=6.9, color=COL_MUTED)

    ax1.text(2.40, 1.018, "1.0x parity", va="bottom", ha="right", fontsize=6.6, fontweight="bold", color=COL_GREEN)

    # Compact footprint drop callout in top-left open region
    fp = bench["footprint"]
    dylib_mib = fp["dylib_bytes"] / (1024 * 1024)
    ax1.text(
        0.00,
        1.50,
        f"Shared lib: 37.5 -> {dylib_mib:.2f} MiB ({37.5 / dylib_mib:.1f}x)\nCargo.lock: 201 -> {fp['lock_crates']} crates, 0 git deps",
        va="top",
        ha="left",
        fontsize=6.5,
        color=COL_INK,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "linewidth": 0.6},
    )

    ax1.set_xticks(stages)
    ax1.set_xticklabels(stage_labels, fontsize=6.9)
    ax1.set_xlim(-0.22, 2.42)
    ax1.set_ylim(0.72, 1.54)
    ax1.set_ylabel("Speedup vs MOSEK (MOSEK / IPM)")
    ax1.set_title("(a) Hardest dense models crossing 1.0x", loc="left", pad=6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle=":", linewidth=0.6, color=COL_GRID, zorder=1)
    ax1.legend(
        frameon=False,
        loc="lower right",
        fontsize=6.6,
        handlelength=1.5,
        labelspacing=0.22,
        borderaxespad=0.25,
    )

    # ------------------------------------------------------------------
    # Panel (b): All 10 paired benchmarks vs MOSEK 11.2.8 (10 / 10 wins)
    # ------------------------------------------------------------------
    rows = []
    for r in hubbard:
        rows.append((r["case"], r["speedup_opt"], "hubbard"))
    for r in pauli_c:
        rows.append((r["case"], r["speedup_opt"], "pauli_c"))
    for r in pauli_r:
        rows.append((r["case"], r["speedup_ipm"], "pauli_r"))

    y = np.arange(len(rows))
    vals = [r[1] for r in rows]
    labels = [r[0] for r in rows]
    bar_colors = [
        COL_GREEN if r[2] == "hubbard" else (COL_GREEN_BAR if r[2] == "pauli_c" else COL_BLUE)
        for r in rows
    ]

    ax2.axvline(1.0, color=COL_INK, linestyle="--", linewidth=0.95, zorder=2)
    bars = ax2.barh(y, vals, height=0.62, color=bar_colors, edgecolor="none", zorder=3)

    # Group separators
    ax2.axhline(3.5, color="#cbd5e1", linestyle=":", linewidth=0.75, zorder=1)
    ax2.axhline(6.5, color="#cbd5e1", linestyle=":", linewidth=0.75, zorder=1)

    max_v = max(vals)
    ax2.set_xscale("log")
    ax2.set_xlim(0.75, max(16.5, max_v * 2.15))
    ax2.set_xticks([1, 2, 4, 8])
    ax2.set_xticklabels(["1x", "2x", "4x", "8x"])
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.3, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Optimizer speedup = MOSEK / hermiferro (> 1x wins)")
    ax2.set_title("(b) Unified IPM status (10 of 10 wins)", loc="left", pad=6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle=":", linewidth=0.6, color=COL_GRID, zorder=1)
    ax2.set_axisbelow(True)

    for bar, (_, val, _) in zip(bars, rows):
        ax2.text(
            val * 1.11,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}x",
            va="center",
            ha="left",
            fontsize=6.8,
            fontweight="bold",
            color=COL_INK,
        )

    # Subtle family badges along far right
    badge_x = max(15.6, max_v * 2.02)
    ax2.text(badge_x, 0.2, "Hubbard", ha="right", va="center", fontsize=6.5, fontweight="bold", color=COL_GREEN,
             bbox={"boxstyle": "round,pad=0.16", "facecolor": "#ecfdf5", "edgecolor": "none"})
    ax2.text(badge_x, 4.0, "Complex Pauli", ha="right", va="center", fontsize=6.5, fontweight="bold", color="#047857",
             bbox={"boxstyle": "round,pad=0.16", "facecolor": "#ecfdf5", "edgecolor": "none"})
    ax2.text(badge_x, 7.0, "Real Pauli", ha="right", va="center", fontsize=6.5, fontweight="bold", color=COL_BLUE,
             bbox={"boxstyle": "round,pad=0.16", "facecolor": "#eff6ff", "edgecolor": "none"})

    fig.subplots_adjust(left=0.085, right=0.985, top=0.89, bottom=0.22)
    fig.savefig(OUT_SVG, format="svg")
    plt.close(fig)
    print(f"Wrote {OUT_SVG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
