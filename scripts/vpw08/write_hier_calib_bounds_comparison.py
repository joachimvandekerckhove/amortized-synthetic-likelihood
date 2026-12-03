#!/usr/bin/env python3
"""Build hierarchical calibration comparison markdown (paper vs previous vs new JSON)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CALIB_KEYS = [
    "delta_0",
    "delta_1",
    "alpha_0",
    "alpha_1",
    "tau_0",
    "drift_lambda",
]

# Paper reference (main.tex hierarchical extension prose)
PAPER_K150: dict[str, tuple[str, str]] = {
    "delta_0": (">0.95", "0.90–0.99"),
    "delta_1": (">0.95", "0.90–0.99"),
    "alpha_0": (">0.95", "0.90–0.99"),
    "alpha_1": (">0.95", "0.90–0.99"),
    "tau_0": (">0.95", "0.90–0.99"),
    "drift_lambda": ("0.91", "0.94"),
}

PAPER_K30: dict[str, tuple[str, str]] = {
    "delta_0": ("≥0.93", "nominal"),
    "delta_1": ("≈0.88", "nominal"),
    "alpha_0": ("≥0.93", "nominal"),
    "alpha_1": ("≥0.93", "nominal"),
    "tau_0": ("≥0.93", "nominal"),
    "drift_lambda": ("0.77", "0.93"),
}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def metrics(payload: dict) -> dict[str, tuple[float, float]]:
    studies = payload["studies"]
    out: dict[str, tuple[float, float]] = {}
    cov_block = payload.get("coverage", {})
    for key in CALIB_KEYS:
        true = np.array([s["true_group"][key] for s in studies], dtype=float)
        mean = np.array([s["posterior"][key]["mean"] for s in studies], dtype=float)
        r = float(np.corrcoef(true, mean)[0, 1])
        cov = float(cov_block[key]["coverage_95"])
        out[key] = (r, cov)
    return out


def fmt_rc(r: float, cov: float) -> str:
    return f"{r:.3f}, {cov:.3f}"


def fmt_paper(pair: tuple[str, str]) -> str:
    r, cov = pair
    return f"{r}, {cov}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prev150", type=Path, required=True)
    ap.add_argument("--prev30", type=Path, required=True)
    ap.add_argument("--new150", type=Path, required=True)
    ap.add_argument("--new30", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    prev150 = metrics(load(args.prev150))
    prev30 = metrics(load(args.prev30))
    new150 = metrics(load(args.new150))
    new30 = metrics(load(args.new30))

    new150_payload = load(args.new150)
    max_rhat = new150_payload.get("convergence", {}).get("max_rhat")

    lines = [
        "# Hierarchical calibration bounds rerun comparison",
        "",
        "Comparison of calibration recovery (Pearson *r* between true group parameters and "
        "posterior means across studies; Cov = nominal 95% interval coverage).",
        "",
        f"- Previous JSON snapshots: `{args.prev150}`, `{args.prev30}` (captured before K=150 rerun).",
        f"- New K=150 JSON: `{args.new150}` (runtime_s={new150_payload.get('runtime_s'):.1f}, "
        f"max Rhat={max_rhat:.4f}).",
        f"- New K=30 JSON: `{args.new30}`.",
        "",
        "Paper values from main.tex hierarchical extension (qualitative ranges where noted).",
        "",
        "| Parameter | Paper K=150 (r, Cov) | Previous JSON K=150 (r, Cov) | "
        "New K=150 (r, Cov) | Paper K=30 (r, Cov) | Previous JSON K=30 (r, Cov) | "
        "New K=30 (r, Cov) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    for key in CALIB_KEYS:
        lines.append(
            "| "
            + " | ".join(
                [
                    key,
                    fmt_paper(PAPER_K150[key]),
                    fmt_rc(*prev150[key]),
                    fmt_rc(*new150[key]),
                    fmt_paper(PAPER_K30[key]),
                    fmt_rc(*prev30[key]),
                    fmt_rc(*new30[key]),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            f"- Paper K=150 max Rhat reported as 1.009; new run max Rhat = {max_rhat:.4f}.",
            "- Location hyperparameters + τ₀ in paper K=150: all r > 0.95; coverage 0.90–0.99 (aggregate).",
        ]
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
