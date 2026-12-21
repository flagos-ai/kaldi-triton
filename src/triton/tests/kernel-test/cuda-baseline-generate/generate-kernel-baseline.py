#!/usr/bin/env python3
"""Generate CUDA kernel baseline bundles for shared kernel tests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
SCRIPT_ROOT = THIS_DIR.parent / "kernel-test-script"
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from registry import generate_cuda_baseline_bundle, list_modules  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate CUDA baseline bundle for kernel tests")
    parser.add_argument("--module", required=True, choices=list_modules())
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260415)
    args = parser.parse_args(argv)

    metadata, _ = generate_cuda_baseline_bundle(args.module, args.output_dir, seed=args.seed)

    print(f"baseline_module: {metadata['module']}")
    print(f"baseline_backend: {metadata['backend']}")
    print(f"cases: {len(metadata['cases'])}")
    print(f"out: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
