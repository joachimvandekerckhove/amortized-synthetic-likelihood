"""Figure helpers for VPW08 paper illustrations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from asl.figures import COLUMN_WIDTH_IN, MPLSTYLE_PATH

from mcmc import BF_EPS
from paths import (
    COLLAPSE_DRAWS_NPZ,
    COLLAPSE_JSON,
    DDM3_JSON,
    DDM4_CHANGE_RESPONSE_JSON,
    DDM4_JSON,
    EZ_JSON,
    FIG_DELTA_KAPPA,
    FIG_DDM4_CHANGE_RESPONSE_STAR,
    FIG_DDM4_STAR,
    FIG_EZ_STAR,
    FIGURES_DIR,
)

COLORS = ("#0072B2", "#D55E00", "#009E73")
MARKERS = ("o", "s", "^")

# main.tex includes each star at width=0.48\\columnwidth; match that print size.
STAR_PANEL_WIDTH_IN = COLUMN_WIDTH_IN * 0.48
STAR_PAD_INCHES = 0.02

FAMILY_STYLE = {
    "mu": {"color": COLORS[2], "marker": MARKERS[2]},
    "lambda": {"color": COLORS[0], "marker": MARKERS[0]},
    "gamma": {"color": COLORS[1], "marker": MARKERS[1]},
}


def _block(fit: dict, key: str) -> dict:
    if key.startswith("gamma_"):
        return fit["gamma"][key]
    return fit[key]


def _posterior_interval(block: dict) -> tuple[float, float, float]:
    mean = float(block["mean"])
    lo = block.get("lo95", block.get("2.5%"))
    hi = block.get("hi95", block.get("97.5%"))
    if lo is None or hi is None:
        sd = float(block.get("sd", 0.0))
        lo = mean - 2.0 * sd
        hi = mean + 2.0 * sd
    return mean, float(lo), float(hi)


def _precision_to_sd(mean: float, lo: float, hi: float) -> tuple[float, float, float]:
    if min(mean, lo, hi) <= 0:
        raise ValueError(f"precision summaries must be positive; got {mean=}, {lo=}, {hi=}")
    return mean**-0.5, hi**-0.5, lo**-0.5


def _apply_paper_style() -> None:
    plt.style.use(MPLSTYLE_PATH)


def _style_axes(ax: plt.Axes) -> None:
    ax.tick_params(direction="out", length=2.5, width=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def plot_star_comparison(
    rows: list[tuple[float, float, float, float, float, float, str]],
    xlabel: str,
    ylabel: str,
    output_path: Path,
) -> None:
    _apply_paper_style()
    side = STAR_PANEL_WIDTH_IN
    fig, ax = plt.subplots(figsize=(side, side))
    _style_axes(ax)
    values = [v for row in rows for v in row[:6]]
    lo, hi = min(values), max(values)
    pad = 0.06 * (hi - lo) if hi > lo else 0.1
    lo -= pad
    hi += pad
    ax.plot([lo, hi], [lo, hi], color="#888888", lw=0.8, zorder=1)
    for x, xlo, xhi, y, ylo, yhi, family in rows:
        sty = FAMILY_STYLE[family]
        ax.errorbar(
            x,
            y,
            xerr=[[x - xlo], [xhi - x]],
            yerr=[[y - ylo], [yhi - y]],
            fmt=sty["marker"],
            color=sty["color"],
            ecolor=sty["color"],
            elinewidth=0.85,
            capsize=2.0,
            capthick=0.85,
            markersize=4.5,
            mew=0.6,
            linestyle="none",
            zorder=2,
        )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=FAMILY_STYLE[fam]["marker"],
            color=FAMILY_STYLE[fam]["color"],
            markerfacecolor=FAMILY_STYLE[fam]["color"],
            markeredgecolor=FAMILY_STYLE[fam]["color"],
            markeredgewidth=0.6,
            linestyle="none",
            markersize=4.5,
        )
        for fam in ("mu", "lambda", "gamma")
    ]
    ax.legend(
        legend_handles,
        [r"$\mu$", r"$\lambda_v$", r"$\gamma_j$"],
        loc="upper left",
        frameon=False,
        handlelength=1.2,
    )
    fig.subplots_adjust(left=0.18, bottom=0.14, right=0.97, top=0.97)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path,
        bbox_inches="tight",
        pad_inches=STAR_PAD_INCHES,
    )
    plt.close(fig)


STAR_PARAMS: list[tuple[str, str]] = [
    ("drift_mu", "mu"),
    ("drift_lambda", "lambda"),
    ("gamma_1", "gamma"),
    ("gamma_2", "gamma"),
    ("gamma_3", "gamma"),
    ("gamma_4", "gamma"),
]


def _star_rows(left: dict, right: dict) -> list[tuple[float, float, float, float, float, float, str]]:
    rows = []
    for key, family in STAR_PARAMS:
        lx, lxlo, lxhi = _posterior_interval(_block(left, key))
        ry, rylo, ryhi = _posterior_interval(_block(right, key))
        if key == "drift_lambda":
            lx, lxlo, lxhi = _precision_to_sd(lx, lxlo, lxhi)
            ry, rylo, ryhi = _precision_to_sd(ry, rylo, ryhi)
        rows.append((lx, lxlo, lxhi, ry, rylo, ryhi, family))
    return rows


def plot_ez_vs_ddm3() -> Path:
    if not EZ_JSON.exists() or not DDM3_JSON.exists():
        raise FileNotFoundError(f"Missing {EZ_JSON} or {DDM3_JSON}")
    ez = json.loads(EZ_JSON.read_text())
    ddm3 = json.loads(DDM3_JSON.read_text())
    rows = _star_rows(ez, ddm3)
    plot_star_comparison(rows, "EZ posterior mean", "ASL posterior mean", FIG_EZ_STAR)
    return FIG_EZ_STAR


def plot_ddm3_vs_ddm4() -> Path:
    if not DDM3_JSON.exists() or not DDM4_JSON.exists():
        raise FileNotFoundError(f"Missing {DDM3_JSON} or {DDM4_JSON}")
    ddm3 = json.loads(DDM3_JSON.read_text())
    ddm4 = json.loads(DDM4_JSON.read_text())
    rows = _star_rows(ddm3, ddm4)
    plot_star_comparison(rows, "DDM3 posterior mean", "DDM4 posterior mean", FIG_DDM4_STAR)
    return FIG_DDM4_STAR


def plot_ddm3_vs_ddm4_change_response() -> Path:
    if not DDM3_JSON.exists() or not DDM4_CHANGE_RESPONSE_JSON.exists():
        raise FileNotFoundError(
            f"Missing {DDM3_JSON} or {DDM4_CHANGE_RESPONSE_JSON}"
        )
    ddm3 = json.loads(DDM3_JSON.read_text())
    ddm4 = json.loads(DDM4_CHANGE_RESPONSE_JSON.read_text())
    plot_star_comparison(
        _star_rows(ddm3, ddm4),
        "DDM3 posterior mean",
        "DDM4 posterior mean",
        FIG_DDM4_CHANGE_RESPONSE_STAR,
    )
    return FIG_DDM4_CHANGE_RESPONSE_STAR


# Illustration of the collapsing bound a(t) = A / (1 + exp(k (t - t0))) (left panel).
BOUND_INITIAL_WIDTH = 1.4
BOUND_ONSET_S = 0.25
ILLUSTRATION_RATES = (
    (0.0, "#8c8c8c", "-"),
    (1.0, "#55a868", (0, (3.7, 1.6))),
    (3.0, "#dd8452", (0, (1.0, 1.65))),
)
PATH_DRIFT = 0.8
PATH_SEED = 10503
PATH_STEP_S = 0.001
TIME_AXIS_END_S = 2.4

# Posterior histogram of delta_kappa (right panel).
HIST_BIN_WIDTH = 0.025
BAR_OUTSIDE_NULL = "#8c8c8c"
BAR_INSIDE_NULL = "#c7c7c7"


def collapse_bound(rate: float, time_s: np.ndarray) -> np.ndarray:
    elapsed = np.maximum(time_s - BOUND_ONSET_S, 0.0)  # the bound is flat until onset
    return BOUND_INITIAL_WIDTH / (1.0 + np.exp(rate * elapsed))


def simulate_evidence_path(seed: int = PATH_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Evidence path that stays at zero until BOUND_ONSET_S, then diffuses with drift."""
    rng = np.random.default_rng(seed)
    n_steps = int(round((TIME_AXIS_END_S - BOUND_ONSET_S) / PATH_STEP_S))
    increments = PATH_DRIFT * PATH_STEP_S + np.sqrt(PATH_STEP_S) * rng.standard_normal(n_steps)
    time_s = np.concatenate([[0.0], BOUND_ONSET_S + PATH_STEP_S * np.arange(n_steps + 1)])
    evidence = np.concatenate([[0.0, 0.0], np.cumsum(increments)])
    return time_s, evidence


def first_passage_index(rate: float, time_s: np.ndarray, evidence: np.ndarray) -> int | None:
    crossed = np.flatnonzero(np.abs(evidence) >= collapse_bound(rate, time_s))
    return int(crossed[0]) if crossed.size else None


def _draw_bound_illustration(ax: plt.Axes) -> None:
    time_s, evidence = simulate_evidence_path()
    grid = np.linspace(0.0, TIME_AXIS_END_S, 400)
    passages = [first_passage_index(rate, time_s, evidence) for rate, _, _ in ILLUSTRATION_RATES]
    stop = max(i for i in passages if i is not None)
    ax.plot(time_s[: stop + 1], evidence[: stop + 1], color="#c8c8c8", lw=0.55, zorder=1)
    for (rate, color, dashes), passage in zip(ILLUSTRATION_RATES, passages):
        for sign in (1.0, -1.0):
            ax.plot(grid, sign * collapse_bound(rate, grid), color=color, ls=dashes, lw=1.0, zorder=2)
        if passage is not None:
            sign = np.sign(evidence[passage])
            ax.plot(time_s[passage], sign * collapse_bound(rate, time_s[passage]), "o",
                    color=color, ms=3.0, zorder=3)
    half = BOUND_INITIAL_WIDTH / 2.0
    ax.set_xlim(0.0, TIME_AXIS_END_S)
    ax.set_ylim(-1.1 * half, 1.24 * half)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([-0.5, 0.0, 0.5])
    ax.set_xlabel("Time")
    ax.set_ylabel("Evidence")


def _draw_delta_kappa_histogram(ax: plt.Axes, delta_draws: np.ndarray, epsilon: float) -> None:
    low = np.floor(delta_draws.min() / HIST_BIN_WIDTH) * HIST_BIN_WIDTH
    high = np.ceil(delta_draws.max() / HIST_BIN_WIDTH) * HIST_BIN_WIDTH
    edges = np.round(np.arange(low, high + HIST_BIN_WIDTH / 2, HIST_BIN_WIDTH), 10)
    counts, _ = np.histogram(delta_draws, bins=edges)
    inside = (edges[:-1] >= -epsilon - 1e-9) & (edges[1:] <= epsilon + 1e-9)
    ax.axvspan(-epsilon, epsilon, color="black", alpha=0.04, lw=0)
    ax.bar(edges[:-1], counts, width=HIST_BIN_WIDTH, align="edge", edgecolor="white", lw=0.4,
           color=np.where(inside, BAR_INSIDE_NULL, BAR_OUTSIDE_NULL))
    ax.axvline(0.0, color="#555555", lw=0.8)
    ax.set_xticks([-0.2, -0.1, 0.0, 0.1, 0.2])
    ax.set_xticklabels(["\u22120.2", "", "0.0", "", "0.2"])  # +-0.1 are the shaded edges
    ax.set_yticks([])
    ax.set_ylim(bottom=0.0)
    ax.set_xlim(-0.27, 0.27)
    ax.set_xlabel(r"$\Delta k$")
    ax.spines["left"].set_visible(False)


def plot_delta_kappa() -> Path:
    npz_path = COLLAPSE_DRAWS_NPZ if COLLAPSE_DRAWS_NPZ.exists() else COLLAPSE_JSON.with_suffix(".npz")
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing {COLLAPSE_DRAWS_NPZ} or {COLLAPSE_JSON.with_suffix('.npz')}")
    delta_draws = np.load(npz_path)["delta_kappa"]
    _apply_paper_style()
    fig, (ax_bounds, ax_hist) = plt.subplots(1, 2, figsize=(3.2, 1.5), gridspec_kw={"wspace": 0.42, "width_ratios": (1.0, 1.3)})
    _draw_bound_illustration(ax_bounds)
    _draw_delta_kappa_histogram(ax_hist, delta_draws, BF_EPS)
    for ax in (ax_bounds, ax_hist):
        _style_axes(ax)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DELTA_KAPPA, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return FIG_DELTA_KAPPA


def plot_all() -> list[Path]:
    paths = [
        plot_ez_vs_ddm3(),
        plot_ddm3_vs_ddm4_change_response(),
        plot_delta_kappa(),
    ]
    if DDM4_JSON.exists():
        paths.append(plot_ddm3_vs_ddm4())
    for path in paths:
        print(f"[vpw08:figures] Wrote {path}")
    return paths
