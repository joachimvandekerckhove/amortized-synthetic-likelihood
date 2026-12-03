#!/usr/bin/env python3
"""Build hierarchical calibration comparison table (paper vs pre-rerun vs new bounds)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PARAM_LABELS = {
    "delta_0": r"$\delta_0$ ($\beta_{0,\mathrm{v}}$)",
    "delta_1": r"$\delta_1$ ($\beta_{1,\mathrm{v}}$)",
    "alpha_0": r"$\alpha_0$ ($\beta_{0,a}$)",
    "alpha_1": r"$\alpha_1$ ($\beta_{1,a}$)",
    "tau_0": r"$\tau_0$",
    "drift_lambda": r"$\lambda_v$",
}

PAPER_K150 = {
    "max_rhat": ("1.009", ""),
    "delta_0": (">0.95", "0.90--0.99"),
    "delta_1": (">0.95", "0.90--0.99"),
    "alpha_0": (">0.95", "0.90--0.99"),
    "alpha_1": (">0.95", "0.90--0.99"),
    "tau_0": (">0.95", "0.90--0.99"),
    "drift_lambda": ("0.91", "0.94"),
}

PAPER_K30 = {
    "delta_0": ("$\\geq 0.93$", "nominal"),
    "delta_1": ("$\\approx 0.88$", "nominal"),
    "alpha_0": ("$\\geq 0.93$", "nominal"),
    "alpha_1": ("$\\geq 0.93$", "nominal"),
    "tau_0": ("$\\geq 0.93$", "nominal"),
    "drift_lambda": ("0.77", "0.93"),
}


def metrics_from_json(path: Path) -> dict:
    data = json.loads(path.read_text())
    out: dict[str, tuple[str, str]] = {}
    out["max_rhat"] = (f"{data['convergence']['max_rhat']:.3f}", "")
    for key in data["calibration_parameters"]:
        t = np.array([s["true_group"][key] for s in data["studies"]])
        p = np.array([s["posterior"][key]["mean"] for s in data["studies"]])
        r = float(np.corrcoef(t, p)[0, 1])
        cov = float(data["coverage"][key]["coverage_95"])
        out[key] = (f"{r:.3f}", f"{cov:.3f}")
    return out


def fmt_pair(pair: tuple[str, str]) -> str:
    r, c = pair
    if not c:
        return r
    return f"{r} / {c}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--k150", type=Path, required=True)
    parser.add_argument("--k30", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    snap = json.loads(args.snapshot.read_text())
    prev150 = {k: (f"{v['r']:.3f}", f"{v['coverage_95']:.3f}") for k, v in snap["k150"].items() if k != "max_rhat"}
    prev150["max_rhat"] = (f"{snap['k150']['max_rhat']:.3f}", "")
    prev30 = {k: (f"{v['r']:.3f}", f"{v['coverage_95']:.3f}") for k, v in snap["k30"].items() if k != "max_rhat"}
    prev30["max_rhat"] = (f"{snap['k30']['max_rhat']:.3f}", "")

    new150 = metrics_from_json(args.k150)
    new30 = metrics_from_json(args.k30)

    rows = [
        "max_rhat",
        "delta_0",
        "delta_1",
        "alpha_0",
        "alpha_1",
        "tau_0",
        "drift_lambda",
    ]

    lines = [
        "# Hierarchical calibration: paper vs pre-rerun vs new truncation bounds",
        "",
        "Values are Pearson $r$ / 95\\% CI coverage unless noted.",
        "",
        "| Parameter | Paper K=150 | Pre-rerun K=150 | New bounds K=150 | "
        "Paper K=30 | Pre-rerun K=30 | New bounds K=30 |",
        "|---|---|---|---|---|---|",
    ]
    for key in rows:
        label = "max $\\hat{R}$" if key == "max_rhat" else PARAM_LABELS.get(key, key)
        p150 = PAPER_K150.get(key, ("---", "---"))
        p30 = PAPER_K30.get(key, ("---", "---"))
        lines.append(
            f"| {label} | {fmt_pair(p150)} | {fmt_pair(prev150[key])} | "
            f"{fmt_pair(new150[key])} | {fmt_pair(p30)} | {fmt_pair(prev30[key])} | "
            f"{fmt_pair(new30[key])} |"
        )
    lines.append("")
    lines.append(f"New bounds run JSON: `{args.k150.name}`, `{args.k30.name}`.")
    args.out.write_text("\n".join(lines) + "\n")
    print(args.out.read_text())


if __name__ == "__main__":
    main()
