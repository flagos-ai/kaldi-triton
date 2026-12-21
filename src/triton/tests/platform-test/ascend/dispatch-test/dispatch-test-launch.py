#!/usr/bin/env python3
"""Kaldi NPU dispatch-test launcher."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path


TRITON_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = TRITON_ROOT.parent
REPO_ROOT = SRC_ROOT.parent
DISPATCH_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = DISPATCH_ROOT / "manifests" / "npu-dispatch-tests.yaml"
RESULT_DIR = DISPATCH_ROOT / "dispatch-test-result"


def _preflight_env() -> tuple[bool, str, str]:
    try:
        import torch  # noqa: F401
        import torch_npu  # noqa: F401
        if not torch.npu.is_available():
            return False, "torch.npu.is_available() is False (CANN env not sourced or no NPU)", "unknown"
        name = "unknown"
        try:
            name = torch.npu.get_device_name(0)
        except Exception:
            pass
        return True, "", name
    except Exception as exc:
        return False, f"torch_npu unavailable: {exc}", "unknown"


def _load_modules(manifest_path: Path) -> list[tuple[str, str, Path]]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    modules: list[tuple[str, str, Path]] = []
    for case in payload.get("cases", []):
        module = str(case["id"])
        metadata = case.get("metadata", {})
        desc = str(case.get("name", module))
        runner = Path(str(metadata["runner_script"]))
        if not runner.is_absolute():
            runner = REPO_ROOT / runner
        modules.append((module, desc, runner))
    return modules


def _parse_output(stdout: str, stderr: str, returncode: int) -> tuple[int, int, str]:
    if "SKIP:" in stdout:
        return 0, 0, _trim_reason(stdout)

    module_summary = re.search(
        r"Results:\s*(\d+)(?:/\d+)?\s+passed(?:[,\s]+(\d+)(?:/\d+)?\s+failed)?",
        stdout,
    )
    if module_summary:
        passed = int(module_summary.group(1))
        failed = int(module_summary.group(2) or 0)
        return passed, failed, _trim_reason(stderr or stdout)

    if returncode == 0:
        return 0, 0, _trim_reason(stderr or stdout)
    return 0, 1, _trim_reason(stderr or stdout)


def _trim_reason(text: str) -> str:
    compact = " ".join(line.strip() for line in text.splitlines() if line.strip())
    return compact[:400]


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    ccec_dir = "/usr/local/Ascend/cann-8.5.0/aarch64-linux/bin"
    env["PATH"] = f"/usr/bin:/bin:{ccec_dir}:" + env.get("PATH", "")
    env.setdefault("KALDI_NPU_ROOT", str(TRITON_ROOT))
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(TRITON_ROOT) if not existing else f"{TRITON_ROOT}{os.pathsep}{existing}"
    return env


def run_module(module: str, script_path: Path, python_executable: Path) -> dict:
    t0 = time.time()
    try:
        proc = subprocess.run(
            [str(python_executable), str(script_path)],
            capture_output=True,
            text=True,
            timeout=1800,
            cwd=str(TRITON_ROOT),
            env=_build_env(),
        )
        elapsed = time.time() - t0
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""

        if stdout:
            print(stdout, end="", flush=True)
        if stderr:
            print(stderr, end="", file=sys.stderr, flush=True)

        passed, failed, reason = _parse_output(stdout, stderr, proc.returncode)
        status = "PASS" if proc.returncode == 0 and failed == 0 and passed > 0 else ("SKIP" if failed == 0 and passed == 0 else "FAIL")
        if status == "PASS":
            print(
                f"KALDI_TRITON_OP_EVIDENCE module={module} abi=dispatch_smoke "
                f"backend=ascend runtime=acl test=dispatch-test dims=passed:{passed}",
                file=sys.stderr,
                flush=True,
            )
        error = None if proc.returncode in (0, 1) else f"exit({proc.returncode})"
        return {
            "module": module,
            "passed": passed,
            "failed": failed,
            "elapsed": elapsed,
            "status": status,
            "error": error,
            "reason": reason,
        }
    except subprocess.TimeoutExpired:
        return {
            "module": module,
            "passed": 0,
            "failed": 1,
            "elapsed": time.time() - t0,
            "status": "TIMEOUT",
            "error": "TIMEOUT after 1800s",
            "reason": "TIMEOUT after 1800s",
        }
    except Exception:
        return {
            "module": module,
            "passed": 0,
            "failed": 1,
            "elapsed": time.time() - t0,
            "status": "ERROR",
            "error": traceback.format_exc(),
            "reason": "launcher exception",
        }


def build_report(results: list[dict], timestamp: str, total_elapsed: float, manifest_path: Path, npu_name: str) -> str:
    total_pass = sum(item["passed"] for item in results)
    total_fail = sum(item["failed"] for item in results)
    total_cases = total_pass + total_fail
    rate = f"{total_pass / total_cases * 100:.1f}%" if total_cases else "N/A"

    lines = [
        "# Dispatch Test Execution Report",
        "",
        f"**Execution Time**: {timestamp}",
        f"**NPU Device**: {npu_name}",
        f"**Manifest**: `{manifest_path}`",
        f"**Total Elapsed**: {total_elapsed:.1f}s",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total Cases | {total_cases} |",
        f"| Passed | {total_pass} |",
        f"| Failed | {total_fail} |",
        f"| Pass Rate | {rate} |",
        "",
        "## Module Details",
        "",
        "| Module | Passed | Failed | Elapsed(s) | Status | Reason |",
        "|---|:---:|:---:|:---:|:---:|---|",
    ]

    for item in results:
        lines.append(
            f"| {item['module']} | {item['passed']} | {item['failed']} | "
            f"{item['elapsed']:.1f} | {item['status']} | {item['reason']} |"
        )

    failed = [item for item in results if item["failed"] > 0 or item.get("error")]
    lines += ["", "## Failure Details", ""]
    if not failed:
        lines.append("No failed cases.")
    else:
        for item in failed:
            lines.append(f"### {item['module']}")
            if item.get("error"):
                lines.append("```")
                lines.append(str(item["error"])[:4000])
                lines.append("```")
            elif item["reason"]:
                lines.append(f"- {item['reason']}")
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Kaldi NPU dispatch-test launcher")
    parser.add_argument("--module", default=None, help="Run a single module")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Dispatch manifest path")
    parser.add_argument("--python-executable", type=Path, default=Path(sys.executable), help="Python interpreter used for module runners")
    parser.add_argument("--no-force-rebuild", action="store_true", help="Compatibility flag; module runners default to no force rebuild")
    parser.add_argument("--no-report", action="store_true", help="Do not write result markdown")
    args = parser.parse_args()

    manifest_path = args.manifest if args.manifest.is_absolute() else (REPO_ROOT / args.manifest)
    modules = _load_modules(manifest_path)
    if args.module:
        modules = [item for item in modules if item[0] == args.module]
        if not modules:
            print(f"ERROR: unknown module '{args.module}'.")
            return 1

    ok, reason, npu_name = _preflight_env()
    if not ok:
        print(f"[dispatch-test] SKIP: {reason}")
        results = [
            {"module": module, "passed": 0, "failed": 0, "elapsed": 0.0, "status": "SKIP", "error": None, "reason": reason}
            for module, _, _ in modules
        ]
        if not args.no_report:
            RESULT_DIR.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d%H%M")
            out = RESULT_DIR / (f"dispatch-test-result-{args.module}-{stamp}.md" if args.module else f"dispatch-test-result-{stamp}.md")
            out.write_text(
                build_report(results, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 0.0, manifest_path, npu_name),
                encoding="utf-8",
            )
            print(f"[dispatch-test] Report written to: {out}")
        return 0

    results: list[dict] = []
    total_t0 = time.time()
    for module, _, runner in modules:
        print(f"\n=== [dispatch-test] {module} ===")
        results.append(run_module(module, runner, args.python_executable))

    total_elapsed = time.time() - total_t0
    total_fail = sum(item["failed"] for item in results)

    if not args.no_report:
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d%H%M")
        out = RESULT_DIR / (f"dispatch-test-result-{args.module}-{stamp}.md" if args.module else f"dispatch-test-result-{stamp}.md")
        out.write_text(
            build_report(results, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), total_elapsed, manifest_path, npu_name),
            encoding="utf-8",
        )
        print(f"\n[dispatch-test] Report written to: {out}")

    return 1 if total_fail > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
