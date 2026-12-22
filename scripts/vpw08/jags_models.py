"""JAGS model strings for VPW08 hierarchical fits (JNNX v2 synthetic likelihood)."""

from __future__ import annotations

DDM3_SLUG = "ddm3"
DDM4_SLUG = "ddm4"
COLLAPSE_SLUG = "ddmcollapsesig"

DDM3_N_SUMM = 3
DDM4_N_SUMM = 5
COLLAPSE_N_SUMM = 4

# Upper bound of the uniform prior on each collapse rate (inside the 0-6 training range).
# The Bayes factor for delta_kappa reads this constant, so the two cannot drift apart.
COLLAPSE_KAPPA_PRIOR_UPPER = 5.0

# Simple hierarchical calibration (appendix listing and simulate-and-recover).
SIMPLE_HIER_DRIFT_TRUNC = (-2.0, 2.0)
SIMPLE_HIER_BOUND_TRUNC = (0.50, 2.0)
SIMPLE_HIER_NONDT_TRUNC = (0.150, 0.450)


def _dnorm_sd(mu: float, sd: float) -> str:
    """JAGS dnorm(mu, tau) with tau = 1/sd^2 (second argument is precision, not SD)."""
    return f"dnorm({mu:g}, pow({sd:g}, -2))"


def _metaregression_lines(*, quality_var: str = "Q") -> list[str]:
    return [
        "    drift_mu ~ dnorm(0, 1)",
        "    drift_lambda ~ dgamma(2, 1)",
        "    for (i in 1:4) {",
        "        gamma[i] ~ dnorm(0, 1)",
        "    }",
        "    for (j in 1:5) {",
        f"        drift_pred[j] <- drift_mu + A[j] * (gamma[1] * {quality_var}[j] + gamma[2] * C[j] "
        f"+ gamma[3] * {quality_var}[j] * C[j]) + (1 - A[j]) * gamma[4]",
        "    }",
    ]


def _sl_block(
    slug: str,
    n_summ: int,
    param_args: str,
    n_trials_expr: str,
    *,
    include_ppc: bool,
) -> list[str]:
    lines = [
        f"        obs[cell,1:{n_summ}] ~ {slug}_sl({param_args}, {n_trials_expr})"
    ]
    if include_ppc:
        lines.append(
            f"        obs_rep[cell,1:{n_summ}] ~ {slug}_sl({param_args}, {n_trials_expr})"
        )
    return lines


def build_ddm3_simple_metaregression_model(*, include_ppc: bool = False) -> str:
    """DDM3 hierarchy with continuous drift and binary boundary predictors."""
    lines = [
        "model {",
        f"    delta_0 ~ {_dnorm_sd(0.0, 0.45)}",
        f"    delta_1 ~ {_dnorm_sd(0.0, 0.45)}",
        f"    alpha_0 ~ {_dnorm_sd(1.5, 0.35)}",
        f"    alpha_1 ~ {_dnorm_sd(0.0, 0.35)}",
        f"    tau_0 ~ {_dnorm_sd(0.35, 0.08)}",
        "    drift_lambda ~ dgamma(2, 1) T(1, )",
        "    for (cell in 1:K) {",
        "        drift_pred[cell] <- delta_0 + delta_1 * x_drift[cell]",
        "        bound_mean[cell] <- alpha_0 + alpha_1 * x_bound[cell]",
        f"        bound[cell] ~ dnorm(bound_mean[cell], bound_cell_tau) "
        f"T({SIMPLE_HIER_BOUND_TRUNC[0]:g}, {SIMPLE_HIER_BOUND_TRUNC[1]:g})",
        f"        nondt[cell] ~ dnorm(tau_0, nondt_cell_tau) "
        f"T({SIMPLE_HIER_NONDT_TRUNC[0]:g}, {SIMPLE_HIER_NONDT_TRUNC[1]:g})",
        f"        drift[cell] ~ dnorm(drift_pred[cell], drift_lambda) "
        f"T({SIMPLE_HIER_DRIFT_TRUNC[0]:g}, {SIMPLE_HIER_DRIFT_TRUNC[1]:g})",
    ]
    lines.extend(
        _sl_block(
            DDM3_SLUG,
            DDM3_N_SUMM,
            "drift[cell], bound[cell], nondt[cell]",
            "n_trials[cell]",
            include_ppc=include_ppc,
        )
    )
    lines.extend(["    }", "}"])
    return "\n".join(lines)


def monitor_ddm3_simple_metaregression(*, include_ppc: bool = False) -> list[str]:
    names = [
        "delta_0",
        "delta_1",
        "alpha_0",
        "alpha_1",
        "tau_0",
        "drift_lambda",
    ]
    if include_ppc:
        return names
    return names


def build_ddm3_ezmatched_model(*, include_ppc: bool = False) -> str:
    """EZ-matched VPW08 hierarchy with ddm3 synthetic likelihood."""
    lines = [
        "model {",
        *_metaregression_lines(),
        "    for (cell in 1:K) {",
        "        bound[cell] ~ dgamma(2, 1) T(0.501, 1.999)",
        "        nondt[cell] ~ dexp(1) T(0.151, 0.449)",
        "        drift[cell] ~ dnorm(drift_pred[cond[cell]], drift_lambda) T(-1.999, 1.999)",
    ]
    lines.extend(
        _sl_block(
            DDM3_SLUG,
            DDM3_N_SUMM,
            "drift[cell], bound[cell], nondt[cell]",
            "n_trials[cell]",
            include_ppc=include_ppc,
        )
    )
    lines.extend(["    }", "}"])
    return "\n".join(lines)


def build_ddm4_model(
    *, include_ppc: bool = False, change_response_bias: bool = True
) -> str:
    """Fit a shared starting point in physical-response (default) or accuracy coordinates."""
    lines = [
        "model {",
        *_metaregression_lines(),
        "    w ~ dunif(0.15, 0.85)",
        "    for (cell in 1:K) {",
        "        a[cell] ~ dunif(0.5, 2.0)",
        "        t0[cell] ~ dunif(0.15, 0.45)",
        "        v[cell] ~ dnorm(drift_pred[cond[cell]], drift_lambda) T(-1.999, 1.999)",
    ]
    bias_arg = "w"
    if change_response_bias:
        # The emulator's upper bound is correct: change when A=1, no change when A=0.
        lines.append("        w_correct[cell] <- A[cond[cell]] * w + (1 - A[cond[cell]]) * (1 - w)")
        bias_arg = "w_correct[cell]"
    lines.extend(
        _sl_block(
            DDM4_SLUG,
            DDM4_N_SUMM,
            f"v[cell], a[cell], t0[cell], {bias_arg}",
            "n_trials[cell]",
            include_ppc=include_ppc,
        )
    )
    lines.extend(["    }", "}"])
    return "\n".join(lines)


def build_collapse_delta_kappa_model(*, include_ppc: bool = False) -> str:
    """Collapsing-bound VPW08 with shared kappa in change conditions."""
    lines = [
        "model {",
        *_metaregression_lines(),
        f"    kappa_change ~ dunif(0, {COLLAPSE_KAPPA_PRIOR_UPPER:.1f})",
        f"    kappa_nochange ~ dunif(0, {COLLAPSE_KAPPA_PRIOR_UPPER:.1f})",
        "    delta_kappa <- kappa_nochange - kappa_change",
        "    for (cell in 1:K) {",
        "        bound[cell] ~ dgamma(2, 1) T(0.501, 1.999)",
        "        nondt[cell] ~ dexp(1) T(0.151, 0.449)",
        "        drift[cell] ~ dnorm(drift_pred[cond[cell]], drift_lambda) T(-1.499, 1.499)",
        "        kappa[cell] <- A[cond[cell]] * kappa_change + (1 - A[cond[cell]]) * kappa_nochange",
    ]
    lines.extend(
        _sl_block(
            COLLAPSE_SLUG,
            COLLAPSE_N_SUMM,
            "bound[cell], drift[cell], kappa[cell], nondt[cell]",
            "n_trials[cell]",
            include_ppc=include_ppc,
        )
    )
    lines.extend(["    }", "}"])
    return "\n".join(lines)


def monitor_ddm3_ezmatched(*, include_ppc: bool = False) -> list[str]:
    base = [
        "drift_mu",
        "drift_lambda",
        "gamma",
        "drift_pred",
        "drift",
        "bound",
        "nondt",
        "deviance",
    ]
    if include_ppc:
        base.append("obs_rep")
    return base


def monitor_ddm4(*, include_ppc: bool = False) -> list[str]:
    base = [
        "drift_mu",
        "drift_lambda",
        "gamma",
        "w",
        "drift_pred",
        "v",
        "a",
        "t0",
        "deviance",
    ]
    if include_ppc:
        base.append("obs_rep")
    return base


def monitor_collapse_delta_kappa(*, include_ppc: bool = False) -> list[str]:
    base = [
        "drift_mu",
        "drift_lambda",
        "gamma",
        "kappa_change",
        "kappa_nochange",
        "delta_kappa",
        "drift_pred",
        "drift",
        "bound",
        "nondt",
        "deviance",
    ]
    if include_ppc:
        base.append("obs_rep")
    return base
