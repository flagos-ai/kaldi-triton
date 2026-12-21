#!/usr/bin/env python3
"""Prepare kernel-test build artifacts without running replay."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from builders.build_manager import prepare_kernel_build  # noqa: E402
from core.manifest import load_manifest  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare kernel-test build artifacts")
    parser.add_argument("--platform", required=True, help="Target platform, e.g. nvidia")
    parser.add_argument("--manifest", required=True, type=Path, help="Kernel manifest path")
    parser.add_argument("--module", default=None, help="Optional module/case filter")
    parser.add_argument("--build-root", type=Path, required=True, help="Build output root")
    parser.add_argument("--force-rebuild", action="store_true", help="Force rebuild of kernel artifacts")
    parser.add_argument("--dry-run", action="store_true", help="Only emit plan and signature")
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    selected_cases = list(manifest.cases)
    if args.module not in (None, "", "all"):
        selected_cases = [
            case for case in selected_cases
            if case.case_id == args.module or str(case.metadata.get("legacy_module", case.case_id)) == args.module
        ]
        if not selected_cases:
            raise ValueError(f"Unknown module '{args.module}' for manifest {manifest.name}")

    result = prepare_kernel_build(
        platform_name=args.platform,
        manifest=manifest,
        selected_cases=selected_cases,
        build_root=args.build_root,
        build_mode="always" if args.force_rebuild else "auto",
        dry_run=args.dry_run,
    )
    print(f"status: {result.status}")
    print(f"build_plan: {result.build_plan_path}")
    print(f"build_signature: {result.build_signature_path}")
    print(f"artifacts: {result.artifact_manifest_path}")
    if result.reason:
        print(f"reason: {result.reason}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
