# VPW08 shape-perception illustrations

Reproduces the three hierarchical MCMC analyses and figures from the VPW08
paper example using the `ddm3`, `ddm4`, and `ddmcollapsesig` emulators.

## Prerequisites

- Python environment: `pip install -e ".[jags,dev]"` from repo root
- JAGS 4.x and GNU `parallel` (each fit uses four parallel chains via py2jags)
- Emulators wired: `make ddm3 ddm4 ddmcollapsesig` (installs JAGS `.so` modules)
- **EZ reference fit:** R + R2jags (`fit_ez.R`). If R is unavailable, place
  `data/vpw08/ez_fit_reference.json` (normalized EZ posterior summaries).

## Reproduce

From the repository root:

```bash
make vpw08
```

Or from this directory:

```bash
make -C scripts/vpw08 all
```

## Outputs

| File | Description |
|------|-------------|
| `results/vpw08/ez_fit.json` | EZ hierarchical reference |
| `results/vpw08/ddm3_ezmatched_fit.json` | DDM3 + EZ-matched priors |
| `results/vpw08/ddm4_change_response_fit.json` | DDM4 hierarchical fit (shared starting bias relative to physical `'change'` response; default) |
| `results/vpw08/ddm4_fit.json` | DDM4 hierarchical fit (accuracy-coded starting bias; optional via `python scripts/vpw08/run.py fit-ddm4-accuracy-coded`) |
| `results/vpw08/collapse_delta_kappa_fit.json` | Collapsing-bound delta-kappa summary |
| `results/vpw08/collapse_delta_kappa_draws.npz` | Posterior draws of `delta_kappa`, `kappa_change`, and `kappa_nochange` |
| `figures/vpw08/*.pdf` | Star plots and delta-kappa figure |

## Environment variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `ASL_VPW08_FORCE` | `0` | Set to `1` to re-run despite converged JSON |
| `ASL_VPW08_N_ITER` | `2500` | MCMC iterations per chain |
| `ASL_VPW08_N_BURNIN` | `250` | Burn-in per chain |
| `ASL_VPW08_RHAT_GATE` | `1.05` | Convergence threshold |

## Simple hierarchical calibration (simulate-and-recover)

Simplified two-predictor DDM3 hierarchy: **one participant per cell** with a
unique continuous `x_drift` and person-specific binary `x_bound`; shared nondt
mean `tau_0`. Cell-level drift, boundary, and nondt are truncated normals (fixed
cell SDs). Not part of `make vpw08 all`.

```bash
export LD_LIBRARY_PATH=$PWD/tmp/ddm3.jnnx_build:${LD_LIBRARY_PATH:-}
ASL_SIMPLE_HIER_N_STUDIES=200 ASL_SIMPLE_HIER_WORKERS=6 \
  python scripts/vpw08/simple_hierarchical_calibration.py
```

| Variable | Default | Purpose |
|----------|---------|---------|
| `ASL_SIMPLE_HIER_N_STUDIES` | `200` | Number of synthetic datasets |
| `ASL_SIMPLE_HIER_WORKERS` | `6` | Parallel study fits |
| `ASL_SIMPLE_HIER_SEED` | `20261012` | Master RNG seed |
| `ASL_SIMPLE_HIER_N_TRIALS` | `200` | Trials per participant (cell) |
| `ASL_SIMPLE_HIER_N_CELLS` | `30` | Participants (cells) per synthetic study |
| `ASL_SIMPLE_HIER_DESIGN_SEED` | `20261012` | RNG seed for `build_simple_design()` in tests only |
| `ASL_SIMPLE_HIER_X_DRIFT_LO` / `HI` | `-1.0` / `1.0` | Person-specific drift covariate range |
| `ASL_SIMPLE_HIER_X_DRIFT_MODE` | `uniform` | `uniform` (random per cell) or `grid` (evenly spaced); redrawn each replication |
| `ASL_SIMPLE_HIER_DRIFT_LAMBDA_MIN` | `1.0` | Lower bound on drift precision (simulation + JAGS `T(1.0,)` in simple model) |
| `ASL_SIMPLE_HIER_CALIB_JSON` | (default path) | Override output JSON path for calibration runs |

Outputs: `results/vpw08/ddm3_simple_hierarchical_calibration.json`,
`figures/vpw08/ddm3_simple_hierarchical_calibration.pdf`.

The manuscript reports two settings with 200 replications each: 150 participants
per replication (`ASL_SIMPLE_HIER_N_CELLS=150`) and 30 participants (the default).
Each run overwrites the figure; set `ASL_SIMPLE_HIER_CALIB_JSON` to keep the two
result files apart.

## Tests

```bash
make -C scripts/vpw08 test
```
