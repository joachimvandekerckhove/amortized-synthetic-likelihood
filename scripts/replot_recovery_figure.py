#!/usr/bin/env python3
"""Regenerate recovery.pdf from recovery_subjects.json (no MCMC rerun)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asl.figures import plot_recovery_diagnostics  # noqa: E402
from models.catalog import get_model  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--figure-path", type=Path, default=None)
    args = parser.parse_args(argv)

    results_dir = args.results_dir or (ROOT / "results" / args.slug)
    subjects_path = results_dir / "recovery_subjects.json"
    if not subjects_path.is_file():
        raise FileNotFoundError(subjects_path)

    payload = json.loads(subjects_path.read_text(encoding="ascii"))
    names = tuple(payload["param_names"])
    true = np.asarray(payload["true"], dtype=np.float64)
    est = np.asarray(payload["est"], dtype=np.float64)
    ci_lo = np.asarray(payload["ci_lo"], dtype=np.float64)
    ci_hi = np.asarray(payload["ci_hi"], dtype=np.float64)

    model = get_model(args.slug)
    figure_path = args.figure_path or (ROOT / "figures" / args.slug / "recovery.pdf")
    plot_recovery_diagnostics(
        model,
        true,
        est,
        ci_lo,
        ci_hi,
        figure_path,
        param_names=names,
    )
    print(f"[replot_recovery_figure] Wrote {figure_path}")


if __name__ == "__main__":
    main()
