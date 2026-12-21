"""Report writers for official Kaldi unit tests."""

from __future__ import annotations

import json
from pathlib import Path


def write_reports(run_dir: Path, summary: dict) -> dict[str, Path]:
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "summary.json"
    md_path = run_dir / "report.md"

    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(_render_markdown(summary), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


def _render_markdown(summary: dict) -> str:
    counts = summary["counts"]
    lines = [
        "# Kaldi Official Unit-Test Report",
        "",
        f"- Suite: `{summary['suite_name']}`",
        f"- Platform: `{summary['platform']}`",
        f"- Requested Platform: `{summary.get('requested_platform', summary['platform'])}`",
        f"- Configured Platform: `{summary.get('configured_platform', '')}`",
        f"- Accelerator Runtime: `{summary.get('accelerator_runtime', '')}`",
        f"- Mode: `{summary['mode']}`",
        f"- Backend: `{summary['backend']}`",
        f"- Requested Backend: `{summary.get('requested_backend', summary['backend'])}`",
        f"- Actual Execution Path: `{summary.get('actual_execution_path', '')}`",
        f"- Fallback Status: `{summary.get('fallback_status', '')}`",
        f"- Build Fact Status: `{summary.get('build_fact_status', '')}`",
        f"- Build Fact Message: `{summary.get('build_fact_message', '')}`",
        f"- Runtime Evidence: {_format_evidence(summary.get('runtime_evidence', {}))}",
        f"- Kernel Evidence: {_format_evidence(summary.get('kernel_evidence', {}))}",
        f"- Source Root: `{summary['src_root']}`",
        f"- Manifest: `{summary['manifest_path']}`",
        f"- Generated At: `{summary['generated_at']}`",
        f"- Output Dir: `{summary['output_dir']}`",
        f"- Profile Enabled: `{'yes' if summary['profile']['enabled'] else 'no'}`",
        f"- Profile Tool: `{summary['profile']['tool']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Total | {counts['total']} |",
        f"| Passed | {counts['passed']} |",
        f"| Failed | {counts['failed']} |",
        f"| Known Failed | {counts['known_failed']} |",
        f"| Expected Failed | {counts['expected_failed']} |",
        f"| Unexpected Passed | {counts['unexpected_passed']} |",
        f"| Skipped | {counts['skipped']} |",
        f"| Not Configured | {counts.get('not_configured', 0)} |",
        f"| Fallback | {counts.get('fallback', 0)} |",
        f"| Build Failed | {counts['build_failed']} |",
        f"| Profile Failed | {counts['profile_failed']} |",
    ]

    if summary.get("platform") == "t-head" and summary["profile"].get("enabled"):
        _append_thead_profile_evidence(lines, summary)

    lines.extend(
        [
            "",
            "## Whitelist",
            "",
            f"- Path: `{summary['whitelist']['path']}`",
            f"- Skip Cases: `{len(summary['whitelist']['skip_cases'])}`",
            f"- Known Failures: `{len(summary['whitelist']['known_failures'])}`",
            "",
            "## Results",
            "",
            "| Module | Test | Status | Duration(s) | Profile | Command | Note |",
            "|---|---|---|---:|---|---|---|",
        ]
    )

    for result in summary["results"]:
        lines.append(
            "| {module} | {test} | {status} | {duration:.1f} | {profile} | `{command}` | {note} |".format(
                module=result["module"],
                test=result["test"],
                status=result["status"],
                duration=result["duration"],
                profile=result["profile_status"],
                command=_escape_cell(result.get("command_line", "")),
                note=_escape_cell(result["note"]),
            )
        )

    failures = [
        item
        for item in summary["results"]
        if item["status"] in {"failed", "build_failed", "not_configured", "profile_failed"}
    ]
    if failures:
        lines.extend(["", "## Failure Details", ""])
        for item in failures:
            lines.append(f"### {item['module']} / {item['test']}")
            lines.append(f"- Status: `{item['status']}`")
            lines.append(f"- Note: {item['note']}")
            lines.append(f"- Command: `{item.get('command_line', '')}`")
            lines.append(f"- Stdout: `{item['stdout']}`")
            lines.append(f"- Stderr: `{item['stderr']}`")
            if item.get("profile_artifacts"):
                lines.append("- Profile Artifacts:")
                for artifact in item["profile_artifacts"][:20]:
                    lines.append(f"  - `{artifact}`")
            if item["profile_matches"]:
                lines.append("- Profile Matches:")
                for match in item["profile_matches"][:20]:
                    location = match.get("file", "-")
                    value = match.get("value", "").replace("`", "'")
                    lines.append(f"  - `{location}`: `{value}`")
            lines.append("")

    known_failures = [item for item in summary["results"] if item["status"] == "known_failed"]
    if known_failures:
        lines.extend(["", "## Known Failures", ""])
        for item in known_failures:
            lines.append(f"- `{item['module']}` / `{item['test']}`: {item['note']}")

    skipped = [item for item in summary["results"] if item["status"] == "skipped"]
    if skipped:
        lines.extend(["", "## Skipped", ""])
        for item in skipped:
            lines.append(f"- `{item['module']}` / `{item['test']}`: {item['note']}")

    return "\n".join(lines) + "\n"


def _escape_cell(value: str) -> str:
    return value.replace("|", "\\|")


def _append_thead_profile_evidence(lines: list[str], summary: dict) -> None:
    rows: list[tuple[str, str, str, str, str, str]] = []
    for result in summary["results"]:
        analysis = result.get("profile_analysis") or {}
        evidence = analysis.get("thead_evidence") or {}
        if not evidence:
            continue
        kernel_trace = evidence.get("hggc_kernel_trace") or {}
        rows.append(
            (
                result["module"],
                result["test"],
                str(len(evidence.get("allowed_ppu_sdk_cuda_compat_dependencies") or [])),
                str(len(evidence.get("forbidden_dependency_matches") or [])),
                str(kernel_trace.get("state", "")),
                ",".join(analysis.get("failure_reasons") or []),
            )
        )
    if not rows:
        return
    lines.extend(
        [
            "",
            "## T-Head Profile Evidence",
            "",
            "| Module | Test | Allowed PPU SDK CUDA-Compat Deps | Forbidden Vendor Deps | HGGC Kernel Trace | Failure Reasons |",
            "|---|---|---:|---:|---|---|",
        ]
    )
    for module, test, allowed_count, forbidden_count, kernel_state, failure_reasons in rows:
        lines.append(
            f"| {module} | {test} | {allowed_count} | {forbidden_count} | "
            f"{_escape_cell(kernel_state)} | {_escape_cell(failure_reasons)} |"
        )


def _format_evidence(evidence: dict) -> str:
    if not evidence:
        return "`none`"
    status = evidence.get("status", "")
    path = evidence.get("path", "")
    keys = evidence.get("keys", {})
    key_text = ", ".join(f"{key}={value}" for key, value in keys.items())
    parts = [f"status `{status}`"]
    if path:
        parts.append(f"path `{path}`")
    if key_text:
        parts.append(f"keys `{key_text}`")
    return "; ".join(parts)
