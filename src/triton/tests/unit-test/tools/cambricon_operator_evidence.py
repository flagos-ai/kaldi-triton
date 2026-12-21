#!/usr/bin/env python3
"""Build operator-level evidence from Cambricon unit-test CNPerf output."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


MARKER_PREFIX = "KALDI_TRITON_OP_EVIDENCE"


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    summary_path, run_dir = _resolve_input(Path(args.input).resolve())
    summary = _read_json(summary_path)
    src_root = Path(args.src_root or summary.get("src_root") or _default_src_root()).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else run_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    tests = [_analyze_result(item, src_root) for item in summary.get("results", [])]
    failures = _collect_failures(summary, tests)
    report = {
        "schema_version": "1.0",
        "summary_path": str(summary_path),
        "run_dir": str(run_dir),
        "platform": summary.get("platform"),
        "backend": summary.get("backend"),
        "counts": summary.get("counts", {}),
        "tests": tests,
        "status": "fail" if failures else "pass",
        "failures": failures,
        "notes": [
            "official_profile_covered means the official unit-test executable produced both KALDI_TRITON_OP_EVIDENCE and CNPerf MLU kernel/task evidence.",
            "supplemental_dispatch_profile_covered must be recorded separately for wrapper families not naturally reached by official unit tests.",
        ],
    }
    json_path = output_dir / "full_operator_profile_evidence.json"
    md_path = output_dir / "full_operator_profile_evidence.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return 1 if failures and args.fail_on_missing else 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="unit-test run directory or summary.json")
    parser.add_argument("--output-dir", default=None, help="Directory for full_operator_profile_evidence.json/md")
    parser.add_argument("--src-root", default=None, help="Kaldi src root; defaults to summary src_root")
    parser.add_argument("--fail-on-missing", action="store_true", help="Return non-zero on evidence failures")
    return parser.parse_args(argv)


def _resolve_input(path: Path) -> tuple[Path, Path]:
    summary_path = path if path.is_file() else path / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"summary.json not found: {summary_path}")
    return summary_path, summary_path.parent


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _default_src_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _analyze_result(result: dict[str, Any], src_root: Path) -> dict[str, Any]:
    module = str(result.get("module") or "")
    test = str(result.get("test") or "")
    accelerator_expected = _test_has_cambricon_operator_path(module, test)
    analysis = result.get("profile_analysis") or {}
    evidence = analysis.get("cambricon_evidence") or {}
    marker_hits = evidence.get("marker_hits") or []
    mlu_kernel_hits = evidence.get("mlu_kernel_hits") or []
    forbidden = evidence.get("forbidden_cuda_matches") or result.get("profile_matches") or []
    fallback = evidence.get("fallback_hits") or []
    failure_reasons = list(analysis.get("failure_reasons") or [])

    verdict = "not_accelerator_expected"
    if accelerator_expected:
        if result.get("status") == "passed" and marker_hits and mlu_kernel_hits and not forbidden and not fallback:
            verdict = "official_profile_covered"
        else:
            verdict = "profile_failed"

    return {
        "module": module,
        "test": test,
        "test_id": f"{module}:{test}",
        "status": result.get("status"),
        "profile_status": result.get("profile_status"),
        "accelerator_expected": accelerator_expected,
        "cuda_forbidden_scan": "fail" if forbidden else "pass",
        "forbidden_cuda_matches": forbidden,
        "kaldi_triton_marker": bool(marker_hits),
        "marker_hits": marker_hits[:20],
        "mlu_kernel_task": bool(mlu_kernel_hits),
        "mlu_kernel_hits": mlu_kernel_hits[:20],
        "profile_artifacts": result.get("profile_artifacts", []),
        "failure_reasons": failure_reasons,
        "verdict": verdict,
    }


def _test_has_cambricon_operator_path(module_name: str, test_name: str) -> bool:
    expected = {
        ("chain", "chain-supervision-test"),
        ("cudamatrix", "cu-compressed-matrix-test"),
        ("cudamatrix", "cu-matrix-speed-test"),
        ("cudamatrix", "cu-rand-speed-test"),
        ("cudamatrix", "cu-vector-speed-test"),
        ("cudamatrix", "cu-vector-test"),
        ("nnet3", "nnet-component-test"),
        ("nnet3", "nnet-compute-test"),
        ("nnet3", "nnet-optimize-test"),
    }
    return (module_name, test_name) in expected


def _collect_failures(summary: dict[str, Any], tests: list[dict[str, Any]]) -> list[str]:
    failures: list[str] = []
    counts = summary.get("counts", {})
    for key in ("failed", "build_failed", "profile_failed", "not_configured", "fallback"):
        if counts.get(key, 0):
            failures.append(f"summary count {key}={counts[key]}")
    for test in tests:
        if test["accelerator_expected"] and test["verdict"] != "official_profile_covered":
            reasons = ",".join(test.get("failure_reasons") or ["missing required operator evidence"])
            failures.append(f"{test['test_id']}: {reasons}")
    return failures


def _render_markdown(report: dict[str, Any]) -> str:
    counts = report.get("counts", {})
    lines = [
        "# Cambricon Unit-Test Operator Profile Evidence",
        "",
        f"- Status: `{report['status']}`",
        f"- Run Dir: `{report['run_dir']}`",
        f"- Platform: `{report.get('platform')}`",
        f"- Backend: `{report.get('backend')}`",
        f"- Total: `{counts.get('total', 0)}`",
        f"- Profile Failed: `{counts.get('profile_failed', 0)}`",
        "",
        "## Official Profile Coverage",
        "",
        "| Test | Accelerator Expected | CUDA Scan | Marker | MLU Kernel/Task | Verdict |",
        "|------|----------------------|-----------|--------|-----------------|---------|",
    ]
    for test in report.get("tests", []):
        lines.append(
            "| {test_id} | {accelerator_expected} | {cuda_forbidden_scan} | {marker} | {kernel} | {verdict} |".format(
                test_id=test["test_id"],
                accelerator_expected="yes" if test["accelerator_expected"] else "no",
                cuda_forbidden_scan=test["cuda_forbidden_scan"],
                marker="yes" if test["kaldi_triton_marker"] else "no",
                kernel="yes" if test["mlu_kernel_task"] else "no",
                verdict=test["verdict"],
            )
        )
    if report.get("failures"):
        lines.extend(["", "## Failures", ""])
        lines.extend(f"- `{item}`" for item in report["failures"])
    lines.extend(["", "## Coverage Boundary", ""])
    lines.extend(f"- {note}" for note in report.get("notes", []))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
