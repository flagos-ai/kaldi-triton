"""Report helpers for unified test runners."""

from __future__ import annotations

import json
from pathlib import Path


def render_template_file(template_path: Path, context: dict[str, str]) -> str:
    text = template_path.read_text(encoding="utf-8")
    for key, value in context.items():
        text = text.replace(f"{{{{ {key} }}}}", str(value))
    return text


def render_cases_table(cases: list[dict]) -> str:
    rows = [
        "| Case ID | Name | Entry | Enabled |",
        "|---|---|---|---|",
    ]
    if not cases:
        rows.append("| - | - | - | - |")
        return "\n".join(rows)
    for case in cases:
        rows.append(
            f"| {case.get('id', '-')} | {case.get('name', '-')} | "
            f"{case.get('entry', '-') or '-'} | {case.get('enabled', True)} |"
        )
    return "\n".join(rows)


def render_notes(notes: list[str]) -> str:
    if not notes:
        return "- none"
    return "\n".join(f"- {note}" for note in notes)


def write_report_bundle(artifact_bundle, report_context: dict[str, str], summary_payload: dict) -> None:
    templates_dir = Path(__file__).resolve().parents[1] / "templates"
    report_text = render_template_file(templates_dir / "report.md.j2", report_context)
    artifact_bundle.report_path.write_text(report_text, encoding="utf-8")
    artifact_bundle.summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

