"""Tests for scripts/plot_pairwise_recovery.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "plot_pairwise_recovery",
    _REPO / "scripts" / "plot_pairwise_recovery.py",
)
_mod = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_mod)


def test_plot_pairwise_recovery_writes_pdf(tmp_path):
    n_subj = 20
    payload = {
        "param_names": ["v", "a", "t0"],
        "true": np.random.default_rng(0).uniform(-1, 1, size=(n_subj, 3)).tolist(),
    }
    true = np.asarray(payload["true"])
    est = true + 0.05
    payload["est"] = est.tolist()
    payload["ci_lo"] = (est - 0.1).tolist()
    payload["ci_hi"] = (est + 0.1).tolist()
    subjects = tmp_path / "recovery_subjects.json"
    subjects.write_text(json.dumps(payload), encoding="ascii")
    out = tmp_path / "recovery_pairwise.pdf"
    names, true_arr, est_arr, ci_lo, ci_hi = _mod.load_subjects(subjects)
    _mod.plot_pairwise_recovery(names, true_arr, est_arr, ci_lo, ci_hi, out)
    assert out.exists()
    assert out.stat().st_size > 0
