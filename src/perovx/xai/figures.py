"""XAI figures. Light surface, recessive grid, text in neutral ink. Single-series bars use palette slot 1 (blue); the beeswarm
colours points by feature value with the blue sequential ramp (steps 250 -> 700, so the light end stays visible on the
light surface); points whose feature is undefined are neutral grey."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from perovx.models.figures import BLUE, GRID, INK, INK2, SURFACE, _style  # noqa: E402

UNDEFINED = "#a8a7a1"
RAMP = LinearSegmentedColormap.from_list("blue_seq", ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"])


def _meta(path) -> dict:
    """No creation date in PDFs, so that regenerated figures are byte-identical."""
    return {"metadata": {"CreationDate": None}} if str(path).endswith(".pdf") else {}


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, **_meta(path))
    plt.close(fig)


def bar_h(labels: list[str], values: np.ndarray, title: str, xlabel: str, path: Path, errors: np.ndarray | None = None,
          fmt: str = "{:.3f}", figsize=(8.6, 5.2)):
    """Horizontal bars, largest at the top, direct value labels."""
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    _style(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(values))[::-1]
    ax.barh(y, values, height=0.62, color=BLUE, zorder=2, xerr=errors, error_kw={"ecolor": INK2, "lw": 0.8, "capsize": 2})
    pad = (np.nanmax(values) * 0.015) if len(values) else 0
    for yi, v, e in zip(y, values, errors if errors is not None else np.zeros_like(values)):
        ax.text(v + (e or 0) + pad, yi, fmt.format(v), va="center", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlim(0, np.nanmax(values + (errors if errors is not None else 0)) * 1.15)
    _save(fig, path)


def beeswarm(shap_vals: pd.DataFrame, feat_vals: pd.DataFrame, order: list[str], labels: dict[str, str], title: str, path: Path):
    """SHAP value on x; one row of points per feature (jittered); colour = percentile of the feature value."""
    rng = np.random.RandomState(0)
    fig, ax = plt.subplots(figsize=(8.8, 0.46 * len(order) + 1.8), dpi=150)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    for i, f in enumerate(order[::-1]):
        sv, fv = shap_vals[f].to_numpy(), feat_vals[f].to_numpy(float)
        jitter = rng.uniform(-0.3, 0.3, len(sv))
        undefined = np.isnan(fv)
        if undefined.any():
            ax.scatter(sv[undefined], i + jitter[undefined], s=4, color=UNDEFINED, alpha=0.5, linewidths=0, zorder=2, rasterized=True)
        ok = ~undefined
        if ok.any():
            pct = pd.Series(fv[ok]).rank(pct=True).to_numpy()
            ax.scatter(sv[ok], i + jitter[ok], s=4, c=pct, cmap=RAMP, vmin=0, vmax=1, alpha=0.7, linewidths=0, zorder=3, rasterized=True)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels[f] for f in order[::-1]], fontsize=8)
    ax.set_xlabel("SHAP value: contribution to the predicted ΔHf (eV/atom); right = pushes ΔHf up")
    ax.set_title(title, fontsize=10, loc="left")
    sm = plt.cm.ScalarMappable(cmap=RAMP, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, pad=0.015, fraction=0.025, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"], fontsize=8, color=INK2)
    cb.set_label("feature value (percentile)\ngrey = undefined", fontsize=8, color=INK2)
    cb.outline.set_edgecolor(GRID)
    _save(fig, path)


def small_multiples(panels: list[dict], title: str, path: Path, ncols: int = 3):
    """panels: dicts with x, y (arrays), xlabel, ylabel, kind in {"scatter", "line"}, optional undefined_y (SHAP of undefined rows)."""
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.3 * nrows), dpi=150, squeeze=False)
    for ax, p in zip(axes.ravel(), panels):
        _style(ax)
        ax.axhline(0, color=INK2, lw=0.6, zorder=1) if p.get("zero_line", True) else None
        if p["kind"] == "scatter":
            ax.scatter(p["x"], p["y"], s=5, color=BLUE, alpha=0.45, linewidths=0, zorder=2)
            if p.get("undefined_y") is not None and len(p["undefined_y"]):
                x0 = np.nanmin(p["x"]) - 0.08 * (np.nanmax(p["x"]) - np.nanmin(p["x"]))
                ax.scatter(np.full(len(p["undefined_y"]), x0), p["undefined_y"], s=5, color=UNDEFINED, alpha=0.5, linewidths=0, zorder=2)
                ax.text(x0, ax.get_ylim()[1], "undefined", fontsize=7, color=INK2, ha="center", va="top")
        else:
            ax.plot(p["x"], p["y"], color=BLUE, lw=2, zorder=3)
            if p.get("rug") is not None:
                ax.plot(p["rug"], np.full(len(p["rug"]), ax.get_ylim()[0]), "|", color=INK2, alpha=0.35, ms=5, zorder=1)
        ax.set_xlabel(p["xlabel"], fontsize=8)
        ax.set_ylabel(p["ylabel"], fontsize=8)
        ax.set_title(p.get("title", ""), fontsize=9, loc="left")
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=10, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, facecolor=SURFACE, **_meta(path))
    plt.close(fig)
