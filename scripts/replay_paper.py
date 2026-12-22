#!/usr/bin/env python3
"""Regenerate all manuscript figures from committed result summaries (no training or MCMC)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

RECOVERY_SLUGS = ("ddm3", "ddm4", "ddm4a", "ddmcollapsesig", "dw")
N_STABILITY_SLUGS = ("ddm3", "dw")


def _run(cmd: list[str], *, env_overrides: dict[str, str] | None = None) -> None:
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    if env_overrides:
        env.update(env_overrides)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def main() -> None:
    print("[replay-paper] 1/5 Regenerating parameter recovery & pairwise figures ...")
    for slug in RECOVERY_SLUGS:
        _run([PY, "scripts/replot_recovery_figure.py", "--slug", slug])
        _run([PY, "scripts/plot_pairwise_recovery.py", "--slug", slug])

    print("[replay-paper] 2/5 Regenerating N-stability variance-ratio figures ...")
    for slug in N_STABILITY_SLUGS:
        _run(
            [
                PY,
                "scripts/plot_n_stability.py",
                "--slug",
                slug,
                "--panels",
                "ratio",
                "--figure-path",
                str(ROOT / "figures" / slug / "n_stability.pdf"),
            ]
        )

    print("[replay-paper] 3/5 Regenerating EZ vs. ASL benchmark figure ...")
    _run([PY, "scripts/ddm3/ez_compare.py", "--plot-only"])

    print("[replay-paper] 4/5 Regenerating VPW08 empirical application figures ...")
    _run([PY, "scripts/vpw08/run.py", "figures"])

    print("[replay-paper] 5/5 Regenerating DDM3 simple hierarchical calibration figure ...")
    calib_k150 = ROOT / "results/vpw08/ddm3_simple_hierarchical_calibration_k150.json"
    _run(
        [PY, "scripts/vpw08/simple_hierarchical_calibration.py", "--plot-only"],
        env_overrides={"ASL_SIMPLE_HIER_CALIB_JSON": str(calib_k150)},
    )

    print("[replay-paper] Done. All manuscript figures regenerated under figures/.")


if __name__ == "__main__":
    main()
