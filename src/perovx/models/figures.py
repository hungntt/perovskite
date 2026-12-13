"""Static report figures. Palette slots 1 (blue) and 2 (orange) from the validated reference palette
(light surface #fcfcfb; both pass the categorical checks). Text uses neutral ink, never the series colour."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=3)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def parity_p2(res: pd.DataFrame, title: str, path: Path) -> None:
    """res: min_of_two() output (y, pred, chosen_entry, primary_entry, n_orders)."""
    fig, ax = plt.subplots(figsize=(5.6, 5.4), dpi=150)
    _style(ax)
    two = res["n_orders"] > 1
    wrong = two & (res["chosen_entry"] != res["primary_entry"])
    ok = ~wrong
    lim = (min(res.y.min(), res.pred.min()) - 0.1, max(res.y.max(), res.pred.max()) + 0.1)
    ax.plot(lim, lim, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.scatter(res.y[ok], res.pred[ok], s=9, color=BLUE, alpha=0.55, linewidths=0, zorder=2,
               label=f"order choice matches label (n={int(ok.sum())})")
    ax.scatter(res.y[wrong], res.pred[wrong], s=14, color=ORANGE, alpha=0.9, linewidths=0.4,
               edgecolors=SURFACE, zorder=3, label=f"order choice differs from label (n={int(wrong.sum())})")
    mae = float(np.abs(res.y - res.pred).mean())
    r2 = 1 - float(((res.y - res.pred) ** 2).sum() / ((res.y - res.y.mean()) ** 2).sum())
    ax.text(0.04, 0.96, f"MAE {mae:.3f} eV/atom\nR² {r2:.3f}\nn = {len(res)} compositions",
            transform=ax.transAxes, va="top", color=INK, fontsize=9)
    ax.set_xlim(lim), ax.set_ylim(lim)
    ax.set_xlabel("DFT ΔHf, primary assignment (eV/atom)")
    ax.set_ylabel("predicted ΔHf, lower of both orders (eV/atom)")
    ax.set_title(title, fontsize=10, loc="left")
    leg = ax.legend(loc="lower right", fontsize=8, frameon=False)
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, **({"metadata": {"CreationDate": None}} if str(path).endswith(".pdf") else {}))
    plt.close(fig)


def error_vs_std(abs_err: np.ndarray, std: np.ndarray, title: str, path: Path, n_bins: int = 10) -> float:
    """Binned |error| vs ensemble std (deciles of std) with Spearman rho. Returns rho."""
    rho = float(spearmanr(std, abs_err).correlation)
    d = pd.DataFrame({"e": abs_err, "s": std})
    d["bin"] = pd.qcut(d["s"], n_bins, duplicates="drop")
    b = d.groupby("bin", observed=True).agg(s=("s", "mean"), e=("e", "mean"), n=("e", "size"))
    fig, ax = plt.subplots(figsize=(5.6, 4.2), dpi=150)
    _style(ax)
    ax.scatter(d["s"], d["e"], s=4, color=GRID, alpha=0.9, linewidths=0, zorder=1)
    ax.plot(b["s"], b["e"], color=BLUE, lw=2, zorder=2)
    ax.scatter(b["s"], b["e"], s=40, color=BLUE, edgecolors=SURFACE, linewidths=1.5, zorder=3)
    ax.text(0.04, 0.96, f"Spearman ρ = {rho:.2f}\nmean |error| per decile of std", transform=ax.transAxes,
            va="top", color=INK, fontsize=9)
    ax.set_ylim(0, min(d["e"].max(), 4 * b["e"].max()) * 1.05)
    ax.set_xlabel("ensemble std (eV/atom)")
    ax.set_ylabel("|error| (eV/atom)")
    ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, **({"metadata": {"CreationDate": None}} if str(path).endswith(".pdf") else {}))
    plt.close(fig)
    return rho


def group_leaveout_bars(p5: pd.DataFrame, in_domain_mae: float, title: str, path: Path) -> None:
    """p5: columns group, mae_row, mae_min, n_rows. Two bars per group (per-row vs min-of-two)."""
    labels = {"lanthanides": "lanthanides", "actinides": "actinides", "tm3d": "3d TM",
              "alkali_alkaline_earth": "alkali +\nalk. earth", "noble_4d5d": "4d/5d noble"}
    x = np.arange(len(p5))
    w = 0.38
    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=150)
    _style(ax)
    ax.grid(axis="x", visible=False)
    b1 = ax.bar(x - w / 2 - 0.01, p5["mae_row"], w, color=BLUE, edgecolor=SURFACE, linewidth=1, zorder=2,
                label="per row (both orders)")
    b2 = ax.bar(x + w / 2 + 0.01, p5["mae_min"], w, color=ORANGE, edgecolor=SURFACE, linewidth=1, zorder=2,
                label="min of both orders")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.012, f"{r.get_height():.2f}", ha="center",
                    va="bottom", fontsize=8, color=INK)
    ax.axhline(in_domain_mae, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1,
               label=f"in-domain P2 MAE ({in_domain_mae:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{labels.get(g, g)}\n(n={n})" for g, n in zip(p5["group"], p5["n_rows"])], fontsize=8)
    ax.set_ylabel("MAE (eV/atom)")
    ax.set_title(title, fontsize=10, loc="left")
    leg = ax.legend(loc="upper left", fontsize=8, frameon=False)
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, **({"metadata": {"CreationDate": None}} if str(path).endswith(".pdf") else {}))
    plt.close(fig)
