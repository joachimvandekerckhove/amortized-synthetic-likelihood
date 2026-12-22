#!/usr/bin/env python3
"""Pairwise recovery error plots from recovery_subjects.json."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

from asl.figures import (
    COLUMN_WIDTH_IN,
    ERRORBAR_MS,
    IDENTITY_LINE_KW,
    MPLSTYLE_PATH,
    RECOVERY_INSET_FONTSIZE,
    SERIES_COLORS,
    canonical_recovery_sort_indices,
    column_figsize,
    recovery_param_label,
)

VALID_SLUGS = frozenset({"ddm3", "ddm4", "ddm4a", "ddmcollapsesig", "dw"})
CHI2_2DF_95 = 5.991464547107979


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slug", required=True, choices=sorted(VALID_SLUGS))
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--figure-path", type=Path, default=None)
    return parser.parse_args(argv)


def style_axes(ax: plt.Axes) -> None:
    ax.tick_params(direction="out", length=2.5, width=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def load_subjects(path: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    payload = json.loads(path.read_text(encoding="ascii"))
    names = list(payload["param_names"])
    true = np.asarray(payload["true"], dtype=np.float64)
    est = np.asarray(payload["est"], dtype=np.float64)
    ci_lo = np.asarray(payload["ci_lo"], dtype=np.float64)
    ci_hi = np.asarray(payload["ci_hi"], dtype=np.float64)
    if true.ndim != 2 or est.shape != true.shape:
        raise ValueError(f"Inconsistent array shapes in {path}")
    return names, true, est, ci_lo, ci_hi


def _symmetric_limits(arr: np.ndarray) -> tuple[float, float]:
    max_abs = float(np.max(np.abs(arr)))
    bound = 1.12 * (max_abs + 1e-9)
    return -bound, bound


def _add_covariance_ellipse(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    *,
    color: str,
) -> None:
    if x.size < 3:
        return
    cov = np.cov(np.vstack((x, y)))
    if not np.all(np.isfinite(cov)):
        return
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    angle = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))
    width, height = 2.0 * np.sqrt(CHI2_2DF_95 * eigvals)
    ellipse = Ellipse(
        xy=(float(np.mean(x)), float(np.mean(y))),
        width=float(width),
        height=float(height),
        angle=angle,
        facecolor="none",
        edgecolor=color,
        linewidth=0.85,
        linestyle="-",
        alpha=0.85,
        zorder=3,
    )
    ax.add_patch(ellipse)


def _pair_grid(n_pairs: int) -> tuple[int, int]:
    if n_pairs <= 1:
        return 1, 1
    if n_pairs == 3:
        return 3, 1
    ncols = 2
    nrows = math.ceil(n_pairs / ncols)
    return ncols, nrows


def plot_pairwise_recovery(
    param_names: list[str],
    true: np.ndarray,
    est: np.ndarray,
    ci_lo: np.ndarray,
    ci_hi: np.ndarray,
    figure_path: Path,
) -> None:
    del ci_lo, ci_hi
    order = canonical_recovery_sort_indices(param_names)
    keys = [param_names[i] for i in order]
    errors = (est - true)[:, order]
    labels = [recovery_param_label(k) for k in keys]

    pairs: list[tuple[int, int]] = [
        (j, i) for i in range(len(keys)) for j in range(i)
    ]
    n_pairs = len(pairs)
    ncols, nrows = _pair_grid(n_pairs)

    plt.style.use(MPLSTYLE_PATH)
    if ncols == 3 and nrows == 1:
        figsize = (COLUMN_WIDTH_IN, COLUMN_WIDTH_IN / 2.4)
    elif ncols == 1 and nrows == 1:
        figsize = (COLUMN_WIDTH_IN * 0.65, COLUMN_WIDTH_IN * 0.65)
    else:
        figsize = column_figsize(ncols, nrows, aspect=1.08, pad_in=0.25)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    scatter_color = SERIES_COLORS[0]
    ellipse_color = SERIES_COLORS[5]
    zero_kw = {
        "color": IDENTITY_LINE_KW["color"],
        "linewidth": 0.65,
        "linestyle": "--",
        "alpha": 0.5,
        "zorder": 1,
    }

    for idx, (j, i) in enumerate(pairs):
        row, col = divmod(idx, ncols)
        ax = axes[row, col]
        style_axes(ax)
        ex = errors[:, j]
        ey = errors[:, i]

        xlo, xhi = _symmetric_limits(ex)
        ylo, yhi = _symmetric_limits(ey)
        ax.axhline(0.0, **zero_kw)
        ax.axvline(0.0, **zero_kw)

        ax.plot(
            ex,
            ey,
            linestyle="none",
            marker="o",
            color=scatter_color,
            markersize=ERRORBAR_MS,
            alpha=0.32,
            mew=0.0,
            zorder=2,
        )
        _add_covariance_ellipse(ax, ex, ey, color=ellipse_color)

        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        ax.set_box_aspect(1.0)
        ax.locator_params(axis="both", nbins=3)
        ax.set_xlabel(rf"Error in {labels[j]}")
        ax.set_ylabel(rf"Error in {labels[i]}")

        r = float(np.corrcoef(ex, ey)[0, 1]) if ex.size >= 2 else float("nan")
        ax.text(
            0.05,
            0.95,
            rf"$r={r:.2f}$",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=RECOVERY_INSET_FONTSIZE,
        )

    for idx in range(n_pairs, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row, col].set_visible(False)

    fig.subplots_adjust(hspace=0.58, wspace=0.56)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    results_dir = args.results_dir or (repo_root / "results" / args.slug)
    subjects_path = results_dir / "recovery_subjects.json"
    figure_path = args.figure_path or (
        repo_root / "figures" / args.slug / "recovery_pairwise.pdf"
    )
    if not subjects_path.exists():
        print(
            f"[plot_pairwise_recovery] FAIL: missing {subjects_path}",
            file=sys.stderr,
        )
        sys.exit(1)
    names, true, est, ci_lo, ci_hi = load_subjects(subjects_path)
    plot_pairwise_recovery(names, true, est, ci_lo, ci_hi, figure_path)
    print(f"[plot_pairwise_recovery] Wrote {figure_path}")


if __name__ == "__main__":
    main()
