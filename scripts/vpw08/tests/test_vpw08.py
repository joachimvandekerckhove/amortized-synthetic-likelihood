from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

VPW08_DIR = Path(__file__).resolve().parents[1]
ROOT = VPW08_DIR.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(VPW08_DIR))

from data import build_cells, load_vpw08  # noqa: E402
from jags_models import (  # noqa: E402
    build_collapse_delta_kappa_model,
    build_ddm3_ezmatched_model,
    build_ddm3_simple_metaregression_model,
    build_ddm4_model,
)
from simple_hierarchical_calibration import (  # noqa: E402
    DRIFT_LAMBDA_MIN,
    _precision_interval_to_sd,
    build_simple_design,
    draw_group_parameters,
    simulate_study,
)


def test_load_vpw08_rows():
    df = load_vpw08()
    assert len(df) > 0
    assert set(df.columns) >= {"sub", "cond", "response", "rt"}


@pytest.mark.parametrize("summary", ["ez", "ddm4", "collapse"])
def test_build_cells_shape(summary: str):
    cells = build_cells(summary=summary)
    assert cells["K"] == 45
    assert cells["N_SUBJ"] == 9
    assert cells["obs_raw"].shape == (45, cells["obs_raw"].shape[1])
    assert np.all(np.isfinite(cells["obs_raw"]))


def test_ez_summary_dim():
    cells = build_cells(summary="ez")
    assert cells["obs_raw"].shape[1] == 3


def test_ddm4_summary_dim():
    cells = build_cells(summary="ddm4")
    assert cells["obs_raw"].shape[1] == 5


def test_collapse_summary_dim():
    cells = build_cells(summary="collapse")
    assert cells["obs_raw"].shape[1] == 4


def test_precision_interval_to_sd_inverts_monotone_map():
    mean, lo, hi = _precision_interval_to_sd(4.0, 2.0, 8.0)
    assert mean == pytest.approx(0.5)
    assert lo == pytest.approx(8.0**-0.5)
    assert hi == pytest.approx(2.0**-0.5)


def test_simple_hierarchical_design_and_simulation(monkeypatch):
    monkeypatch.setenv("ASL_SIMPLE_HIER_X_DRIFT_MODE", "uniform")
    template = build_simple_design(n_cells=30, n_trials_per_cell=200, design_seed=0)
    assert template["K"] == 30
    assert template["n_trials"][0] == 200
    assert template["x_drift_mode"] == "uniform"
    assert np.all(template["x_drift"] >= -1.0)
    assert np.all(template["x_drift"] <= 1.0)
    assert set(template["x_bound"]).issubset({0.0, 1.0})
    assert int(np.sum(template["x_bound"] == 0.0)) == 15
    assert int(np.sum(template["x_bound"] == 1.0)) == 15
    rng = np.random.default_rng(0)
    group = draw_group_parameters(rng, template)
    assert group["drift_lambda"] >= DRIFT_LAMBDA_MIN
    cells = simulate_study(rng, template, group, study_idx=0)
    assert cells["obs_raw"].shape == (30, 3)
    assert np.all(np.isfinite(cells["obs_raw"]))


def test_simple_metaregression_jags_model():
    model = build_ddm3_simple_metaregression_model(include_ppc=False)
    assert "delta_0" in model and "x_drift[cell]" in model
    assert "bound_mean[cell]" in model
    assert "bound[cell] ~ dnorm(bound_mean[cell], bound_cell_tau)" in model
    assert "nondt[cell] ~ dnorm(tau_0, nondt_cell_tau)" in model
    assert "ddm3_sl" in model
    assert "dnorm(0, pow(0.45, -2))" in model
    assert "dnorm(0, 0.45)" not in model
    assert "T(0.5, 2)" in model
    assert "T(0.15, 0.45)" in model
    assert "T(-2, 2)" in model


def test_jags_models_use_sl_and_raw_obs():
    for builder, slug in (
        (build_ddm3_ezmatched_model, "ddm3"),
        (build_ddm4_model, "ddm4"),
        (build_collapse_delta_kappa_model, "ddmcollapsesig"),
        (build_ddm3_simple_metaregression_model, "ddm3"),
    ):
        model = builder(include_ppc=True)
        assert f"{slug}_sl" in model
        assert "obs[cell," in model
        assert "obs_std" not in model
        assert "obs_rep[cell," in model
