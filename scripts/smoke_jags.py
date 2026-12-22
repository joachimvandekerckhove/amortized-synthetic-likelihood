#!/usr/bin/env python3
"""Verify active JAGS synthetic-likelihood parity against packaged ONNX emulators."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from asl.onnxruntime_sdk import ensure_onnxruntime_lib_on_path  # noqa: E402
from asl.wire import (  # noqa: E402
    _run_active_jags_parity_check,
    compile_and_install_module,
    validate_package,
)
from models.catalog import get_model  # noqa: E402

DEFAULT_SLUGS = ("ddm3", "ddm4")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--slugs",
        nargs="+",
        default=list(DEFAULT_SLUGS),
        help="Model slugs to verify in JAGS (default: ddm3 ddm4).",
    )
    parser.add_argument(
        "--compile-module",
        action="store_true",
        help="Compile and install each JAGS module from models/<slug>.jnnx before checking parity.",
    )
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    ensure_onnxruntime_lib_on_path(ROOT)

    for slug in args.slugs:
        os.environ["ASL_CONFIG"] = str(ROOT / "configs" / f"{slug}.toml")
        model = get_model(slug)
        package_dir = ROOT / "models" / f"{slug}.jnnx"
        if not package_dir.is_dir():
            raise FileNotFoundError(f"Missing frozen JNNX package: {package_dir}")
        validate_package(package_dir)
        if args.compile_module:
            compile_and_install_module(package_dir)
        _run_active_jags_parity_check(model, package_dir)
        print(f"[smoke-jags] Active JAGS parity OK: {slug} ({package_dir})")


if __name__ == "__main__":
    main()
