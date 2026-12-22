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
    COLLAPSE_KAPPA_PRIOR_UPPER,
    build_collapse_delta_kappa_model,
    build_ddm3_ezmatched_model,
    build_ddm3_simple_metaregression_model,
    build_ddm4_model,
)
from mcmc import (  # noqa: E402
    bayes_factor_null,
    interval_null_bayes_factor,
    normal_null_mass,
    posterior_null_mass,
    triangular_null_mass,
)
from plots import (  # noqa: E402
    BOUND_INITIAL_WIDTH,
    ILLUSTRATION_RATES,
    collapse_bound,
    first_passage_index,
    simulate_evidence_path,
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


def test_ddm4_change_response_bias_flips_only_the_no_change_starting_point():
    default_model = build_ddm4_model(include_ppc=True)
    recoded = build_ddm4_model(include_ppc=True, change_response_bias=True)
    accuracy_coded = build_ddm4_model(include_ppc=True, change_response_bias=False)
    mapping = "w_correct[cell] <- A[cond[cell]] * w + (1 - A[cond[cell]]) * (1 - w)"
    assert default_model == recoded
    assert mapping in recoded
    assert recoded.count("t0[cell], w_correct[cell], n_trials[cell]") == 2
    assert (
        recoded.replace(f"        {mapping}\n", "").replace("w_correct[cell]", "w")
        == accuracy_coded
    )
    cells = build_cells(summary="ddm4")
    np.testing.assert_array_equal(cells["A"][cells["cond"] - 1], cells["cond"] != 5)


def test_triangular_null_mass_matches_monte_carlo():
    rng = np.random.default_rng(1)
    upper = COLLAPSE_KAPPA_PRIOR_UPPER
    delta = rng.uniform(0, upper, 2_000_000) - rng.uniform(0, upper, 2_000_000)
    mass = triangular_null_mass(0.1, upper)
    assert mass == pytest.approx(0.0396, abs=1e-12)
    assert mass == pytest.approx(posterior_null_mass(delta, 0.1), abs=5e-4)


def test_collapse_model_uses_the_kappa_prior_constant():
    model = build_collapse_delta_kappa_model()
    assert f"kappa_change ~ dunif(0, {COLLAPSE_KAPPA_PRIOR_UPPER:.1f})" in model
    assert f"kappa_nochange ~ dunif(0, {COLLAPSE_KAPPA_PRIOR_UPPER:.1f})" in model


def test_interval_null_bayes_factor_is_posterior_odds_over_prior_odds():
    assert interval_null_bayes_factor(0.04, 0.04) == pytest.approx(1.0)
    assert interval_null_bayes_factor(0.0396, 0.8406) == pytest.approx(127.9, rel=2e-3)
    assert interval_null_bayes_factor(0.5, 0.1) < 1.0
    assert interval_null_bayes_factor(0.04, 1.0) == float("inf")


def test_gamma_bayes_factor_uses_the_normal_prior_mass():
    draws = np.random.default_rng(2).normal(0.0, 1.0, 200_000)
    assert bayes_factor_null(draws, 0.1) == pytest.approx(1.0, abs=0.05)
    assert normal_null_mass(0.1) == pytest.approx(0.0797, abs=1e-4)


def test_bound_illustration_starts_at_half_width_and_path_exits_in_rate_order():
    time_s, evidence = simulate_evidence_path()
    for rate, _, _ in ILLUSTRATION_RATES:
        assert collapse_bound(rate, np.array([0.0]))[0] == pytest.approx(BOUND_INITIAL_WIDTH / 2)
    passages = [first_passage_index(rate, time_s, evidence) for rate, _, _ in ILLUSTRATION_RATES]
    assert None not in passages
    assert passages[2] < passages[1] < passages[0]
