#!/usr/bin/env python3
"""Simulate-and-recover for a simplified DDM3 hierarchical metaregression.

Design: continuous predictor on drift (delta), binary predictor on boundary
mean (alpha), and a shared non-decision mean (tau_0). Cell-level drift, boundary,
and nondt are truncated normals around those means (fixed cell-level SDs).
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from jags_models import (  # noqa: E402
    DDM3_SLUG,
    SIMPLE_HIER_BOUND_TRUNC,
    SIMPLE_HIER_DRIFT_TRUNC,
    SIMPLE_HIER_NONDT_TRUNC,
    build_ddm3_simple_metaregression_model,
    monitor_ddm3_simple_metaregression,
)
from mcmc import (  # noqa: E402
    N_BURNIN,
    N_CHAINS,
    N_ITER,
    RHAT_GATE,
    SEED,
    _r_vector,
    convergence_block,
    ensure_jags_runtime,
    summarize_param,
)
from paths import FIG_SIMPLE_HIER_CALIB, SIMPLE_HIER_CALIB_JSON  # noqa: E402

from models.catalog import get_model  # noqa: E402
from models.ddm.bounds import A_PRIOR, T0_PRIOR, prior_midpoint  # noqa: E402

N_STUDIES = int(os.environ.get("ASL_SIMPLE_HIER_N_STUDIES", "200"))
N_WORKERS = int(os.environ.get("ASL_SIMPLE_HIER_WORKERS", "6"))
MASTER_SEED = int(os.environ.get("ASL_SIMPLE_HIER_SEED", "20261012"))
N_TRIALS_PER_CELL = int(os.environ.get("ASL_SIMPLE_HIER_N_TRIALS", "200"))
N_CELLS = int(os.environ.get("ASL_SIMPLE_HIER_N_CELLS", "30"))
DESIGN_SEED = int(os.environ.get("ASL_SIMPLE_HIER_DESIGN_SEED", "20261012"))
X_DRIFT_LO = float(os.environ.get("ASL_SIMPLE_HIER_X_DRIFT_LO", "-1.0"))
X_DRIFT_HI = float(os.environ.get("ASL_SIMPLE_HIER_X_DRIFT_HI", "1.0"))
X_DRIFT_MODE = os.environ.get("ASL_SIMPLE_HIER_X_DRIFT_MODE", "uniform").strip().lower()

# Hyperparameters targeted for calibration reporting (incl. drift precision).
CALIBRATION_KEYS = (
    "delta_0",
    "delta_1",
    "alpha_0",
    "alpha_1",
    "tau_0",
    "drift_lambda",
)

DRIFT_LO, DRIFT_HI = SIMPLE_HIER_DRIFT_TRUNC
BOUND_LO, BOUND_HI = SIMPLE_HIER_BOUND_TRUNC
NONDT_LO, NONDT_HI = SIMPLE_HIER_NONDT_TRUNC
DRIFT_PRED_MAX = 1.0
DRIFT_LAMBDA_MIN = float(os.environ.get("ASL_SIMPLE_HIER_DRIFT_LAMBDA_MIN", "1.0"))


def _precision_interval_to_sd(mean: float, lo: float, hi: float) -> tuple[float, float, float]:
    """Map JAGS precision summaries to SD (dnorm mean, tau with tau = lambda)."""
    if min(mean, lo, hi) <= 0:
        raise ValueError(f"precision summaries must be positive; got {mean=}, {lo=}, {hi=}")
    return mean**-0.5, hi**-0.5, lo**-0.5
BOUND_MEAN_LO, BOUND_MEAN_HI = 0.55, 1.95
NONDT_MEAN_LO, NONDT_MEAN_HI = 0.17, 0.42
ALPHA_0_PRIOR_MEAN = prior_midpoint(*A_PRIOR)
TAU_0_PRIOR_MEAN = prior_midpoint(*T0_PRIOR)
BOUND_CELL_SD = float(os.environ.get("ASL_SIMPLE_HIER_BOUND_CELL_SD", "0.25"))
NONDT_CELL_SD = float(os.environ.get("ASL_SIMPLE_HIER_NONDT_CELL_SD", "0.04"))
BOUND_CELL_TAU = 1.0 / (BOUND_CELL_SD**2)
NONDT_CELL_TAU = 1.0 / (NONDT_CELL_SD**2)


def configure_jnnx_runtime() -> None:
    jnnx_lib = ROOT / "tmp" / "ddm3.jnnx_build"
    if not jnnx_lib.is_dir():
        raise FileNotFoundError(
            f"Missing {jnnx_lib}; run make -C scripts/ddm3 wire-to-jags"
        )
    onnx_pkg = ROOT / "models" / "ddm3.jnnx"
    if not (onnx_pkg / "model.onnx").is_file():
        raise FileNotFoundError(f"Missing emulator package {onnx_pkg}")
    prefix = str(jnnx_lib)
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    if prefix not in existing.split(":"):
        os.environ["LD_LIBRARY_PATH"] = f"{prefix}:{existing}" if existing else prefix


def draw_study_predictors(
    rng: np.random.Generator,
    n_cells: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fresh participant-level predictors for one replication."""
    if n_cells < 2:
        raise ValueError("n_cells must be at least 2 for a drift metaregression slope")
    if n_cells % 2 != 0:
        raise ValueError("n_cells must be even for a balanced 50/50 x_bound design")
    if X_DRIFT_MODE in ("uniform", "random"):
        x_drift = rng.uniform(X_DRIFT_LO, X_DRIFT_HI, size=n_cells).astype(np.float64)
    elif X_DRIFT_MODE in ("grid", "linspace"):
        x_drift = np.linspace(X_DRIFT_LO, X_DRIFT_HI, n_cells, dtype=np.float64)
    else:
        raise ValueError(
            f"Unknown ASL_SIMPLE_HIER_X_DRIFT_MODE={X_DRIFT_MODE!r}; "
            "use uniform or grid"
        )
    n_ones = n_cells // 2
    n_zeros = n_cells - n_ones
    x_bound = np.array([0.0] * n_zeros + [1.0] * n_ones, dtype=np.float64)
    rng.shuffle(x_bound)
    return x_drift, x_bound


def build_study_layout(
    x_drift: np.ndarray,
    x_bound: np.ndarray,
    *,
    n_trials_per_cell: int = N_TRIALS_PER_CELL,
) -> dict:
    """Cell layout and predictors for one replication."""
    n_cells = int(x_drift.shape[0])
    if x_bound.shape != x_drift.shape:
        raise ValueError("x_drift and x_bound must have the same length")
    n_trials = np.full(n_cells, n_trials_per_cell, dtype=np.int64)
    return {
        "K": n_cells,
        "design": "one_person_per_cell",
        "x_drift": x_drift,
        "x_bound": x_bound,
        "n_trials": n_trials,
        "x_drift_mode": X_DRIFT_MODE,
        "x_bound_balance": "50_50",
    }


def build_simple_design(
    *,
    n_cells: int = N_CELLS,
    n_trials_per_cell: int = N_TRIALS_PER_CELL,
    design_seed: int = DESIGN_SEED,
) -> dict:
    """Single-replication layout (tests / metadata); predictors drawn from design_seed."""
    rng = np.random.default_rng(design_seed)
    x_drift, x_bound = draw_study_predictors(rng, n_cells)
    layout = build_study_layout(
        x_drift, x_bound, n_trials_per_cell=n_trials_per_cell
    )
    layout["design_seed"] = design_seed
    return layout


def _trunc_norm(
    rng: np.random.Generator, mean: float, sd: float, lo: float, hi: float
) -> float:
    a, b = (lo - mean) / sd, (hi - mean) / sd
    return float(stats.truncnorm.rvs(a, b, loc=mean, scale=sd, random_state=rng))


def group_params_valid(
    delta_0: float,
    delta_1: float,
    alpha_0: float,
    alpha_1: float,
    tau_0: float,
    drift_lambda: float,
    x_drift: np.ndarray,
    x_bound: np.ndarray,
) -> bool:
    if drift_lambda < DRIFT_LAMBDA_MIN:
        return False
    sd = 1.0 / np.sqrt(drift_lambda)
    drift_pred = delta_0 + delta_1 * x_drift
    if float(np.max(np.abs(drift_pred))) > DRIFT_PRED_MAX:
        return False
    if float(np.min(drift_pred - 2.5 * sd)) < DRIFT_LO:
        return False
    if float(np.max(drift_pred + 2.5 * sd)) > DRIFT_HI:
        return False
    bound_pred = alpha_0 + alpha_1 * x_bound
    if np.any(bound_pred < BOUND_MEAN_LO) or np.any(bound_pred > BOUND_MEAN_HI):
        return False
    if not (NONDT_MEAN_LO <= tau_0 <= NONDT_MEAN_HI):
        return False
    return True


def draw_group_parameters(
    rng: np.random.Generator,
    template: dict,
    *,
    max_attempts: int = 5000,
) -> dict[str, float]:
    x_drift = template["x_drift"]
    x_bound = template["x_bound"]
    for _ in range(max_attempts):
        delta_0 = float(rng.normal(0.0, 0.45))
        delta_1 = float(rng.normal(0.0, 0.45))
        drift_lambda = float(rng.gamma(shape=2.0, scale=1.0))
        if drift_lambda < DRIFT_LAMBDA_MIN:
            continue
        alpha_0 = float(rng.normal(ALPHA_0_PRIOR_MEAN, 0.35))
        alpha_1 = float(rng.normal(0.0, 0.35))
        tau_0 = float(rng.normal(TAU_0_PRIOR_MEAN, 0.08))
        if group_params_valid(
            delta_0,
            delta_1,
            alpha_0,
            alpha_1,
            tau_0,
            drift_lambda,
            x_drift,
            x_bound,
        ):
            return {
                "delta_0": delta_0,
                "delta_1": delta_1,
                "drift_lambda": drift_lambda,
                "alpha_0": alpha_0,
                "alpha_1": alpha_1,
                "tau_0": tau_0,
            }
    raise RuntimeError("Could not draw group parameters in valid ranges")


def simulate_study(
    rng: np.random.Generator,
    template: dict,
    group: dict[str, float],
    study_idx: int,
) -> dict:
    x_drift = template["x_drift"]
    x_bound = template["x_bound"]
    k = template["K"]
    drift_pred = group["delta_0"] + group["delta_1"] * x_drift
    sd = 1.0 / np.sqrt(group["drift_lambda"])

    model = get_model(DDM3_SLUG)
    obs = np.empty((k, 3), dtype=np.float64)
    drift = np.empty(k, dtype=np.float64)
    bound = np.empty(k, dtype=np.float64)
    nondt = np.empty(k, dtype=np.float64)

    for cell in range(k):
        drift[cell] = _trunc_norm(rng, drift_pred[cell], sd, DRIFT_LO, DRIFT_HI)
        bound_mean = group["alpha_0"] + group["alpha_1"] * x_bound[cell]
        bound[cell] = _trunc_norm(
            rng, bound_mean, BOUND_CELL_SD, BOUND_LO, BOUND_HI
        )
        nondt[cell] = _trunc_norm(
            rng, group["tau_0"], NONDT_CELL_SD, NONDT_LO, NONDT_HI
        )
        params = np.array([drift[cell], bound[cell], nondt[cell]], dtype=np.float64)
        seed = MASTER_SEED + 1_000_003 * study_idx + cell
        row = model.simulate_summaries(params, int(template["n_trials"][cell]), seed)
        if not np.all(np.isfinite(row)):
            raise RuntimeError(f"Invalid simulation study={study_idx} cell={cell}")
        obs[cell] = row

    return {
        "K": k,
        "x_drift": x_drift,
        "x_bound": x_bound,
        "n_trials": template["n_trials"],
        "obs_raw": obs,
        "true_group": {key: group[key] for key in CALIBRATION_KEYS},
        "true_drift_pred": drift_pred.tolist(),
        "true_drift": drift.tolist(),
        "true_bound": bound.tolist(),
        "true_nondt": nondt.tolist(),
    }


def jags_data(cells: dict) -> dict:
    return {
        "K": int(cells["K"]),
        "n_trials": cells["n_trials"].tolist(),
        "obs": cells["obs_raw"].tolist(),
        "x_drift": cells["x_drift"].tolist(),
        "x_bound": cells["x_bound"].tolist(),
        "bound_cell_tau": BOUND_CELL_TAU,
        "nondt_cell_tau": NONDT_CELL_TAU,
    }


def _chain_inits_simple(k_cells: int, seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    inits = []
    for chain in range(N_CHAINS):
        inits.append(
            {
                "delta_0": float(rng.normal(0, 0.3)),
                "delta_1": float(rng.normal(0, 0.3)),
                "alpha_0": float(rng.normal(ALPHA_0_PRIOR_MEAN, 0.2)),
                "alpha_1": float(rng.normal(0, 0.2)),
                "tau_0": float(rng.normal(TAU_0_PRIOR_MEAN, 0.05)),
                "drift_lambda": float(rng.uniform(DRIFT_LAMBDA_MIN + 0.1, 3.0)),
                "drift": _r_vector(np.clip(rng.normal(0, 0.5, size=k_cells), -1.9, 1.9)),
                "bound": _r_vector(rng.uniform(0.8, 1.5, size=k_cells)),
                "nondt": _r_vector(rng.uniform(0.18, 0.35, size=k_cells)),
            }
        )
    return inits


@dataclass(frozen=True)
class StudySettings:
    study_idx: int
    n_iter: int
    n_burnin: int


def _fit_one_study(settings: StudySettings) -> dict:
    configure_jnnx_runtime()
    ensure_jags_runtime()
    os.chdir(ROOT)

    from py2jags import run_jags

    rng = np.random.default_rng(MASTER_SEED + 19_007 * settings.study_idx)
    x_drift, x_bound = draw_study_predictors(rng, N_CELLS)
    template = build_study_layout(x_drift, x_bound)
    group = draw_group_parameters(rng, template)
    cells = simulate_study(rng, template, group, settings.study_idx)
    data = jags_data(cells)

    t0 = time.monotonic()
    result = run_jags(
        model_string=build_ddm3_simple_metaregression_model(include_ppc=False),
        data_dict=data,
        monitorparams=monitor_ddm3_simple_metaregression(include_ppc=False),
        nchains=N_CHAINS,
        nsamples=settings.n_iter,
        nburnin=settings.n_burnin,
        thin=1,
        init=_chain_inits_simple(cells["K"], seed=MASTER_SEED + settings.study_idx),
        modules=["dic", f"{DDM3_SLUG}_emulator"],
        parallel=True,
        maxcores=N_CHAINS,
        verbosity=0,
    )
    runtime_s = time.monotonic() - t0
    conv = convergence_block(result)

    posterior = {key: summarize_param(result, key) for key in CALIBRATION_KEYS}
    true_group = cells["true_group"]
    covered = {}
    for key in CALIBRATION_KEYS:
        block = posterior[key]
        lo, hi = float(block["lo95"]), float(block["hi95"])
        covered[key] = bool(lo <= float(true_group[key]) <= hi)

    return {
        "study_idx": settings.study_idx,
        "runtime_s": runtime_s,
        "convergence": conv,
        "true_group": true_group,
        "posterior": posterior,
        "covered": covered,
    }


def _coverage_summary(studies: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for key in CALIBRATION_KEYS:
        flags = [bool(s["covered"][key]) for s in studies]
        n = len(flags)
        out[key] = {
            "n_studies": n,
            "coverage_95": float(np.mean(flags)) if n else float("nan"),
        }
    return out


def run_calibration(
    *,
    n_studies: int = N_STUDIES,
    n_workers: int = N_WORKERS,
    n_iter: int = N_ITER,
    n_burnin: int = N_BURNIN,
) -> dict:
    configure_jnnx_runtime()
    t0 = time.monotonic()
    settings = [
        StudySettings(study_idx=i, n_iter=n_iter, n_burnin=n_burnin)
        for i in range(n_studies)
    ]
    print(
        f"[simple-hier-calib] studies={n_studies} cells={N_CELLS} "
        f"predictors=per_replication x_drift={X_DRIFT_MODE} "
        f"x_bound=50_50 workers={n_workers} iter={n_iter} burnin={n_burnin}",
        flush=True,
    )
    if n_workers <= 1:
        studies = [_fit_one_study(s) for s in settings]
    else:
        with Pool(processes=n_workers) as pool:
            studies = pool.map(_fit_one_study, settings)

    total_runtime_s = time.monotonic() - t0
    max_rhat = max(float(s["convergence"]["max_rhat"]) for s in studies)
    n_converged = sum(1 for s in studies if s["convergence"]["converged"])
    coverage = _coverage_summary(studies)

    payload = {
        "model": "ddm3_simple_metaregression_calibration",
        "emulator": DDM3_SLUG,
        "design": {
            "layout": "one_person_per_cell",
            "n_cells": int(N_CELLS),
            "n_trials_per_cell": int(N_TRIALS_PER_CELL),
            "predictors_per_replication": True,
            "x_drift_mode": X_DRIFT_MODE,
            "x_bound_balance": "50_50",
            "predictors": {
                "drift": "person-specific continuous x_drift on delta (delta_0, delta_1)",
                "bound": "person-specific binary x_bound on alpha (alpha_0, alpha_1) mean",
                "nondt": "shared tau_0 mean (no predictor)",
            },
            "cell_likelihood": {
                "drift": "truncated normal around drift_pred, precision drift_lambda",
                "bound": f"truncated normal, sd={BOUND_CELL_SD}",
                "nondt": f"truncated normal, sd={NONDT_CELL_SD}",
            },
        },
        "calibration_parameters": list(CALIBRATION_KEYS),
        "n_studies": n_studies,
        "mcmc": {
            "n_iter": n_iter,
            "n_burnin": n_burnin,
            "n_chains": N_CHAINS,
            "rhat_gate": RHAT_GATE,
            "parallel_workers": n_workers,
        },
        "runtime_s": total_runtime_s,
        "convergence": {
            "max_rhat": max_rhat,
            "n_converged": n_converged,
            "n_studies": n_studies,
            "fraction_converged": n_converged / n_studies if n_studies else float("nan"),
        },
        "coverage": coverage,
        "studies": studies,
    }
    SIMPLE_HIER_CALIB_JSON.parent.mkdir(parents=True, exist_ok=True)
    SIMPLE_HIER_CALIB_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[simple-hier-calib] Wrote {SIMPLE_HIER_CALIB_JSON}", flush=True)
    return payload


def plot_calibration(payload: dict) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from asl.figures import (
        COLUMN_WIDTH_IN,
        ERRORBAR_CAPSIZE,
        ERRORBAR_MS,
        MPLSTYLE_PATH,
        RECOVERY_INSET_FONTSIZE,
        RECOVERY_MARKER_ALPHA,
        RECOVERY_WHISKER_ALPHA,
        _save_figure,
        _style_axes,
        column_figsize,
        configure_identity_recovery_axes,
        panel_grid,
        recovery_param_style,
    )

    studies = payload["studies"]
    keys = list(payload.get("calibration_parameters", CALIBRATION_KEYS))
    # Match Eq. simple-hier-cell: beta_{0,ddmDrift} etc. (macros: v, a, t_0).
    labels = {
        "delta_0": r"$\beta_{0,v}$",
        "delta_1": r"$\beta_{1,v}$",
        "alpha_0": r"$\beta_{0,a}$",
        "alpha_1": r"$\beta_{1,a}$",
        "tau_0": r"$\tau_0$",
        "drift_lambda": r"$\lambda_{v}$",
    }
    style_keys = {
        "delta_0": "v",
        "delta_1": "v",
        "alpha_0": "a0",
        "alpha_1": "a0",
        "tau_0": "t0",
        "drift_lambda": "k",
    }

    plt.style.use(MPLSTYLE_PATH)
    n_params = len(keys)
    ncols, nrows = panel_grid(n_params)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=column_figsize(ncols, nrows),
        squeeze=False,
    )

    for i, key in enumerate(keys):
        row, col = divmod(i, ncols)
        ax = axes[row, col]
        _style_axes(ax)
        sty = recovery_param_style(style_keys[key], panel_index=i)
        x = np.array([s["true_group"][key] for s in studies], dtype=np.float64)
        y = np.array([s["posterior"][key]["mean"] for s in studies], dtype=np.float64)
        ci_lo = np.array([s["posterior"][key]["lo95"] for s in studies], dtype=np.float64)
        ci_hi = np.array([s["posterior"][key]["hi95"] for s in studies], dtype=np.float64)
        if key == "drift_lambda":
            x = x**-0.5
            sd_y, sd_lo, sd_hi = [], [], []
            for mean_p, lo_p, hi_p in zip(y, ci_lo, ci_hi):
                ym, clo, chi = _precision_interval_to_sd(
                    float(mean_p), float(lo_p), float(hi_p)
                )
                sd_y.append(ym)
                sd_lo.append(clo)
                sd_hi.append(chi)
            y = np.array(sd_y, dtype=np.float64)
            ci_lo = np.array(sd_lo, dtype=np.float64)
            ci_hi = np.array(sd_hi, dtype=np.float64)
        err_lo = y - ci_lo
        err_hi = ci_hi - y
        ax.errorbar(
            x,
            y,
            yerr=[err_lo, err_hi],
            fmt="none",
            color=sty["color"],
            ecolor=sty["color"],
            elinewidth=0.6,
            capsize=ERRORBAR_CAPSIZE,
            alpha=RECOVERY_WHISKER_ALPHA,
            zorder=1,
        )
        ax.plot(
            x,
            y,
            linestyle="none",
            marker=sty["marker"],
            color=sty["color"],
            markersize=ERRORBAR_MS,
            alpha=RECOVERY_MARKER_ALPHA,
            mew=0.5,
            zorder=2,
        )
        lo = float(min(x.min(), y.min()))
        hi = float(max(x.max(), y.max()))
        pad = 0.05 * (hi - lo + 1e-9)
        lo -= pad
        hi += pad
        configure_identity_recovery_axes(ax, lo, hi)
        label = labels[key]
        ax.set_xlabel(f"True {label}")
        ax.set_ylabel(f"Posterior mean {label}")
        r = float(np.corrcoef(x, y)[0, 1])
        cov = float(np.mean((x >= ci_lo) & (x <= ci_hi)))
        ax.text(
            0.05,
            0.95,
            rf"$r={r:.3f}$",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=RECOVERY_INSET_FONTSIZE,
        )
        ax.text(
            0.95,
            0.05,
            rf"$\mathrm{{Cov.}}={cov:.3f}$",
            transform=ax.transAxes,
            va="bottom",
            ha="right",
            fontsize=RECOVERY_INSET_FONTSIZE,
        )

    for j in range(n_params, nrows * ncols):
        row, col = divmod(j, ncols)
        axes[row, col].set_visible(False)

    label_pt = float(plt.rcParams["axes.labelsize"])
    gutter_in = (label_pt + 16.0) / 72.0
    panel_w_in = COLUMN_WIDTH_IN / ncols
    wspace = 0.42 + gutter_in / panel_w_in
    fig.subplots_adjust(hspace=0.38, wspace=wspace)
    _save_figure(fig, FIG_SIMPLE_HIER_CALIB)
    return FIG_SIMPLE_HIER_CALIB


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in ("--plot-only", "plot-only"):
        payload = json.loads(SIMPLE_HIER_CALIB_JSON.read_text())
        fig_path = plot_calibration(payload)
        print(f"[simple-hier-calib] Wrote {fig_path}", flush=True)
        return
    payload = run_calibration()
    fig_path = plot_calibration(payload)
    print(f"[simple-hier-calib] Wrote {fig_path}", flush=True)
    cov = payload["coverage"]
    for key in CALIBRATION_KEYS:
        print(f"  {key}: coverage={cov[key]['coverage_95']:.3f}", flush=True)
    print(
        f"[simple-hier-calib] max_rhat={payload['convergence']['max_rhat']:.4f} "
        f"runtime={payload['runtime_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
