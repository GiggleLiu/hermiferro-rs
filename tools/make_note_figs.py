#!/usr/bin/env python3
"""Generate vector SVG benchmark figures for docs/note/note.typ from docs/data/benchmarks.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "docs" / "data" / "benchmarks.json"
FIG_DIR = ROOT / "docs" / "note" / "fig"

COL_COLMAT = "#1d6b57"
COL_COLMAT_LIGHT = "#b9dcd2"
COL_MOSEK = "#476996"
COL_MOSEK_LIGHT = "#c8d5e6"
COL_REAL = "#5c6f7e"
COL_REAL_LIGHT = "#d0dae2"
COL_INK = "#1f2b28"
COL_MUTED = "#596864"
COL_GRID = "#dce3e0"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 9.0,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "axes.edgecolor": "#b8c4c0",
            "axes.linewidth": 0.8,
            "axes.labelcolor": COL_INK,
            "xtick.color": COL_MUTED,
            "ytick.color": COL_INK,
            "text.color": COL_INK,
            "svg.fonttype": "path",
        }
    )


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", linewidth=0.6, color=COL_GRID, zorder=0)
    ax.set_axisbelow(True)


def make_mosek_comparison(bench: dict) -> None:
    hubbard = bench["paired_mosek"]
    pauli_c = bench["paired_pauli_complex"]
    pauli_r = bench["paired_pauli_real"]

    # Panel (a): All 10 paired benchmarks vs MOSEK 11.2.8 (optimizer speedup)
    all_cases = []
    for r in hubbard:
        all_cases.append((r["case"], r["speedup_opt"], "hubbard", f"{r['speedup_opt']:.2f}x"))
    for r in pauli_c:
        all_cases.append((r["case"], r["speedup_opt"], "pauli_c", f"{r['speedup_opt']:.2f}x"))
    for r in pauli_r:
        note = f"{r['speedup_ipm']:.2f}x"
        all_cases.append((r["case"], r["speedup_ipm"], "pauli_r", note))

    labels = [c[0] for c in all_cases]
    ratios = [c[1] for c in all_cases]
    groups = [c[2] for c in all_cases]
    notes = [c[3] for c in all_cases]
    y = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.8, 3.85), gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.56}
    )

    color_map = {"hubbard": COL_COLMAT, "pauli_c": "#2e8a73", "pauli_r": COL_REAL}
    colors = [color_map[g] for g in groups]
    bars = ax1.barh(y, ratios, height=0.62, color=colors, zorder=3)
    ax1.axvline(1.0, color=COL_MUTED, linestyle=":", linewidth=1.1, zorder=2)

    # Group dividers
    n_h = len(hubbard)
    n_pc = len(pauli_c)
    ax1.axhline(n_h - 0.5, color="#b8c4c0", linestyle="--", linewidth=0.75, zorder=1)
    ax1.axhline(n_h + n_pc - 0.5, color="#b8c4c0", linestyle="--", linewidth=0.75, zorder=1)

    max_r = max(ratios)
    ax1.set_xlim(0, max_r * 1.38)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontweight="bold", fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlabel("Optimizer speedup (MOSEK / hermiferro)")
    ax1.set_title("(a) All 10 paired benchmarks vs MOSEK", loc="left", pad=8)
    style_axes(ax1)

    for bar, val, grp, note in zip(bars, ratios, groups, notes):
        col = COL_COLMAT if val >= 1.0 else COL_MUTED
        ax1.text(
            val + max_r * 0.025,
            bar.get_y() + bar.get_height() / 2,
            note,
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold" if val >= 1.0 else "normal",
            color=col,
        )

    # Subtle group badges on right side in open whitespace
    ax1.text(max_r * 1.35, 0.0, "Hubbard", ha="right", va="center", fontsize=7.2, color=COL_COLMAT, fontweight="bold",
             bbox={"boxstyle": "round,pad=0.18", "facecolor": "#eef6f3", "edgecolor": "none"})
    ax1.text(max_r * 1.35, float(n_h), "Complex Pauli", ha="right", va="center", fontsize=7.2, color="#2e8a73", fontweight="bold",
             bbox={"boxstyle": "round,pad=0.18", "facecolor": "#eef6f3", "edgecolor": "none"})
    ax1.text(max_r * 1.35, float(n_h + n_pc), "Real Pauli", ha="right", va="center", fontsize=7.2, color=COL_REAL, fontweight="bold",
             bbox={"boxstyle": "round,pad=0.18", "facecolor": "#f1f4f6", "edgecolor": "none"})

    # Panel (b): Wall-time comparison on the 5 largest models (sparse4, dense4, flux5, pauli-xyz8-full, pauli-12-full)
    big_cases = [
        ("sparse4", hubbard[1]["hermiferro_opt_s"], hubbard[1]["hermiferro_e2e_s"] - hubbard[1]["hermiferro_opt_s"], hubbard[1]["mosek_opt_s"], hubbard[1]["mosek_e2e_s"] - hubbard[1]["mosek_opt_s"]),
        ("dense4", hubbard[2]["hermiferro_opt_s"], hubbard[2]["hermiferro_e2e_s"] - hubbard[2]["hermiferro_opt_s"], hubbard[2]["mosek_opt_s"], hubbard[2]["mosek_e2e_s"] - hubbard[2]["mosek_opt_s"]),
        ("flux5", hubbard[3]["hermiferro_opt_s"], hubbard[3]["hermiferro_e2e_s"] - hubbard[3]["hermiferro_opt_s"], hubbard[3]["mosek_opt_s"], hubbard[3]["mosek_e2e_s"] - hubbard[3]["mosek_opt_s"]),
        ("pauli-xyz8-full", pauli_c[2]["hermiferro_opt_s"], pauli_c[2]["hermiferro_e2e_s"] - pauli_c[2]["hermiferro_opt_s"], pauli_c[2]["mosek_opt_s"], pauli_c[2]["mosek_e2e_s"] - pauli_c[2]["mosek_opt_s"]),
        ("pauli-12-full", pauli_r[2]["ipm_s"], 0.0, pauli_r[2]["mosek_opt_s"], 0.0),
    ]
    by = np.arange(len(big_cases))
    bh = 0.34
    hf_o = np.array([c[1] for c in big_cases])
    hf_b = np.array([max(0.0, c[2]) for c in big_cases])
    mk_o = np.array([c[3] for c in big_cases])
    mk_b = np.array([max(0.0, c[4]) for c in big_cases])

    ax2.barh(by - bh / 2, hf_o, height=bh, color=COL_COLMAT, label="hermiferro opt", zorder=3)
    ax2.barh(by - bh / 2, hf_b, left=hf_o, height=bh, color=COL_COLMAT_LIGHT, hatch="///", edgecolor=COL_COLMAT, linewidth=0.5, label="Julia build", zorder=3)
    ax2.barh(by + bh / 2, mk_o, height=bh, color=COL_MOSEK, label="MOSEK opt", zorder=3)
    ax2.barh(by + bh / 2, mk_b, left=mk_o, height=bh, color=COL_MOSEK_LIGHT, hatch="///", edgecolor=COL_MOSEK, linewidth=0.5, label="MOSEK build", zorder=3)

    max_s = max(float(np.max(mk_o + mk_b)), float(np.max(hf_o + hf_b)))
    ax2.set_xlim(0, max_s * 1.54)
    ax2.set_yticks(by)
    ax2.set_yticklabels([c[0] for c in big_cases], fontweight="bold", fontsize=8.1)
    ax2.invert_yaxis()
    ax2.set_xlabel("Median wall time (seconds)")
    ax2.set_title("(b) Largest models (s)", loc="left", pad=8)
    style_axes(ax2)

    for idx, (ho, hb, mo, mb) in enumerate(zip(hf_o, hf_b, mk_o, mk_b)):
        ht = ho + hb
        mt = mo + mb
        hlbl = f"{ht:.2f}s ({ho:.2f}s)" if hb > 0.05 else f"{ht:.2f}s"
        ax2.text(ht + max_s * 0.025, idx - bh / 2, hlbl, va="center", ha="left", fontsize=7.4, color=COL_COLMAT, fontweight="bold")
        ax2.text(mt + max_s * 0.025, idx + bh / 2, f"{mt:.2f}s", va="center", ha="left", fontsize=7.4, color=COL_MOSEK)

    ax2.legend(frameon=False, loc="lower right", fontsize=7.2, ncol=1)
    fig.subplots_adjust(left=0.175, right=0.985, top=0.90, bottom=0.14)
    fig.savefig(FIG_DIR / "mosek_comparison.svg", format="svg")
    plt.close(fig)


def make_workload_profile(bench: dict) -> None:
    rows = bench["workloads"]
    labels = [r["case"] for r in rows]
    times_ms = [r["solve_s"] * 1000.0 for r in rows]
    regimes = [r["regime"] for r in rows]
    fields = [r["field"] for r in rows]
    y = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.8, 3.35), gridspec_kw={"width_ratios": [1.38, 1.0], "wspace": 0.44}
    )

    # Panel (a): Standalone colmat 0.34.0 solve time (log scale, ms)
    colors = [COL_COLMAT if f == "hermitian" else COL_MOSEK for f in fields]
    bars = ax1.barh(y, times_ms, height=0.58, color=colors, zorder=3)
    ax1.set_xscale("log")
    ax1.set_xlim(8.0, 95000.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontweight="bold", fontsize=8.2)
    ax1.invert_yaxis()
    ax1.set_xlabel("Median solve time (ms, log scale)")
    ax1.set_title("(a) colmat 0.34.0 runtimes (1T)", loc="left", pad=8)
    style_axes(ax1)

    sparse_count = sum(1 for reg in regimes if reg == "term-sparse")
    if 0 < sparse_count < len(rows):
        ax1.axhline(sparse_count - 0.5, color="#b8c4c0", linestyle="--", linewidth=0.8, zorder=1)
        ax1.text(
            82000.0,
            0.0,
            "Term-sparse",
            ha="right",
            va="center",
            fontsize=7.4,
            color=COL_MUTED,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#f3f6f5", "edgecolor": "none"},
        )
        ax1.text(
            82000.0,
            float(sparse_count),
            "Dense",
            ha="right",
            va="center",
            fontsize=7.4,
            color=COL_MUTED,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#f3f6f5", "edgecolor": "none"},
        )

    for bar, r in zip(bars, rows):
        val_ms = r["solve_s"] * 1000.0
        txt = f"{val_ms:.1f} ms" if r["solve_s"] < 0.25 else f"{r['solve_s']:.2f} s"
        ax1.text(
            val_ms * 1.18,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            fontsize=7.6,
            color=COL_INK,
            fontweight="bold",
        )

    ax1.legend(
        handles=[
            Patch(facecolor=COL_COLMAT, label="Hermitian"),
            Patch(facecolor=COL_MOSEK, label="Real symmetric"),
        ],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
        ncol=2,
        fontsize=7.6,
    )

    # Panel (b): End-to-end wall-time split on all 7 paired NCTSSoS Hermitian models
    paired = bench["paired_mosek"] + bench["paired_pauli_complex"]
    py = np.arange(len(paired))
    opt_pct = np.array([100.0 * r["hermiferro_opt_s"] / r["hermiferro_e2e_s"] for r in paired])
    bld_pct = 100.0 - opt_pct

    ax2.barh(py, opt_pct, height=0.56, color=COL_COLMAT, label="Rust solve", zorder=3)
    ax2.barh(
        py,
        bld_pct,
        left=opt_pct,
        height=0.56,
        color=COL_COLMAT_LIGHT,
        hatch="///",
        edgecolor=COL_COLMAT,
        linewidth=0.5,
        label="Julia build",
        zorder=3,
    )
    ax2.set_xlim(0, 100)
    ax2.set_yticks(py)
    ax2.set_yticklabels([r["case"] for r in paired], fontweight="bold", fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlabel("Share of end-to-end time (%)")
    ax2.set_title("(b) End-to-end time share", loc="left", pad=8)
    style_axes(ax2)

    for idx, (op, bp) in enumerate(zip(opt_pct, bld_pct)):
        if op >= 22:
            ax2.text(op / 2, idx, f"{op:.0f}%", va="center", ha="center", fontsize=7.6, color="#ffffff", fontweight="bold")
        if bp >= 22:
            ax2.text(op + bp / 2, idx, f"{bp:.0f}%", va="center", ha="center", fontsize=7.6, color=COL_INK, fontweight="bold")

    ax2.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
        ncol=2,
        fontsize=7.6,
    )

    fig.subplots_adjust(left=0.175, right=0.985, top=0.89, bottom=0.24)
    fig.savefig(FIG_DIR / "workload_profile.svg", format="svg")
    plt.close(fig)


def main() -> int:
    if not DATA_PATH.is_file():
        print(f"error: missing benchmark data file: {DATA_PATH}", file=sys.stderr)
        return 1
    bench = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    make_mosek_comparison(bench)
    make_workload_profile(bench)
    print(f"Wrote 2 vector SVG figures to {FIG_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
