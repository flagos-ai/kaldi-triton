"""Report writers for ASR validation."""

from __future__ import annotations

import json
from pathlib import Path


def write_reports(run_dir: Path, summary: dict) -> dict[str, Path]:
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = _with_metric_notes(summary)
    json_path = run_dir / "summary.json"
    md_path = run_dir / "report.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(summary), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


def _render_markdown(summary: dict) -> str:
    counts = summary["counts"]
    execution = summary.get("execution", {})
    lines = [
        "# Kaldi ASR Test Report",
        "",
        f"- Suite: `{summary['suite']}`",
        f"- Platform: `{summary['platform']}`",
        f"- Backend Selection: `{summary['backend_selection']}`",
        f"- Run ID: `{execution.get('run_id', '-')}`",
        f"- Kaldi Root: `{summary['kaldi_root']}`",
        f"- Resource Root: `{summary['resource_root']}`",
        f"- Manifest: `{summary['manifest_path']}`",
        f"- Generated At: `{summary['generated_at']}`",
        f"- Output Dir: `{summary['output_dir']}`",
        "",
        "## Run Options",
        "",
        "| Option | Value |",
        "|---|---|",
        f"| Backends | `{', '.join(execution.get('backends', []))}` |",
        f"| nj | `{execution.get('nj', '-')}` |",
        f"| cmd | `{execution.get('cmd', '-')}` |",
        f"| max_utts | `{_none_label(execution.get('max_utts'))}` |",
        f"| subset | `{_bool_label(execution.get('subset'))}` |",
        f"| timeout | `{execution.get('timeout', '-')}` |",
        f"| resume | `{_bool_label(execution.get('resume'))}` |",
        f"| runtime_check_scope | `{execution.get('runtime_check_scope', '-')}` |",
        f"| kaldi_root_external | `{_bool_label(execution.get('kaldi_root_external'))}` |",
        f"| perf_mode | `{execution.get('perf_mode', 'none')}` |",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Total | {counts['total']} |",
        f"| Passed | {counts['passed']} |",
        f"| Failed | {counts['failed']} |",
        f"| Blocked | {counts['blocked']} |",
        f"| Skipped | {counts['skipped']} |",
        f"| Partial | {counts['partial']} |",
    ]

    metric_notes = summary.get("metric_notes", {})
    if metric_notes:
        lines.extend(
            [
                "",
                "## Metric Notes",
                "",
                f"- Primary metric: {metric_notes.get('primary_metric', '-')}",
                f"- WER note: {metric_notes.get('wer_note', '-')}",
                f"- CER note: {metric_notes.get('cer_note', '-')}",
                f"- Kaldi label note: {metric_notes.get('kaldi_label_note', '-')}",
            ]
        )

    lines.extend(
        [
            "",
            "## Runtime Checks",
            "",
            "| Check | Status | Detail |",
            "|---|---|---|",
        ]
    )
    for item in summary.get("runtime_checks", []):
        lines.append(f"| {item['name']} | {item['status']} | {_escape(item['detail'])} |")

    if execution.get("fail_fast"):
        lines.extend(
            [
                "",
                "## Fail Fast",
                "",
                "Runtime checks failed, so dataset preparation and decode stages were not started.",
            ]
        )

    lines.extend(
        [
            "",
            "## Dataset Results",
            "",
            "| Dataset | Model | Validation Type | Status | Data | Subset | Note |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for item in summary["results"]:
        data_status = item.get("data", {}).get("status", "-")
        run_options = item.get("run_options", execution)
        subset = _subset_label(run_options)
        lines.append(
            "| {dataset} | {model} | {validation_type} | {status} | {data_status} | {subset} | {note} |".format(
                dataset=item["dataset"],
                model=item.get("model", "-"),
                validation_type=item.get("validation_type", "-"),
                status=item["status"],
                data_status=data_status,
                subset=subset,
                note=_escape(item.get("note", "")),
            )
        )

    backend_rows = []
    for item in summary["results"]:
        for backend in item.get("backend_results", []):
            backend_rows.append((item, backend))
    if backend_rows:
        lines.extend(
            [
                "",
                "## Backend Results",
                "",
                "| Dataset | Backend | Status | Duration(s) | Best WER | Best CER | Decode Dir | Note |",
                "|---|---|---|---:|---|---|---|---|",
            ]
        )
        for item, backend in backend_rows:
            lines.append(
                "| {dataset} | {backend} | {status} | {duration:.1f} | {wer} | {cer} | {decode_dir} | {note} |".format(
                    dataset=item["dataset"],
                    backend=backend.get("backend", "-"),
                    status=backend.get("status", "-"),
                    duration=float(backend.get("duration", 0.0)),
                    wer=_escape(str(backend.get("best_wer", "-"))),
                    cer=_escape(str(backend.get("best_cer", "-"))),
                    decode_dir=_escape(str(backend.get("decode_dir", "-"))),
                    note=_escape(str(backend.get("note", ""))),
                )
            )

    perf_rows = [(item, backend, backend.get("performance")) for item in summary["results"] for backend in item.get("backend_results", []) if backend.get("performance")]
    if perf_rows:
        lines.extend(["", "## Performance Results", "", "| Dataset | Backend | Wall(s) | Audio(s) | RTF | THR(h/h) |", "|---|---|---:|---:|---:|---:|"])
        for item, backend, perf in perf_rows:
            def metric(name: str) -> str:
                value = perf.get(name)
                return "-" if value is None else f"{float(value):.6g}"
            lines.append(f"| {item['dataset']} | {backend.get('backend', '-')} | {metric('wall_time_seconds')} | {metric('total_audio_seconds')} | {metric('rtf')} | {metric('throughput_hours_per_hour')} |")

    comparisons = [item for item in summary["results"] if item.get("comparison")]
    if comparisons:
        lines.extend(
            [
                "",
                "## Comparisons",
                "",
                "| Dataset | Status | Invariant | Note |",
                "|---|---|---|---|",
            ]
        )
        for item in comparisons:
            comparison = item["comparison"]
            lines.append(
                f"| {item['dataset']} | {comparison.get('status', '-')} | "
                f"{comparison.get('invariant', '-')} | {_escape(comparison.get('note', ''))} |"
            )

    vosk_items = [
        item for item in summary["results"]
        if item.get("validation_type") == "vosk_smoke_not_migrated_backend"
    ]
    if vosk_items:
        lines.extend(
            [
                "",
                "## Vosk Smoke Boundary",
                "",
                "The following datasets are smoke coverage only. They are not migrated Kaldi cuda/triton backend validation.",
                "",
            ]
        )
        for item in vosk_items:
            lines.append(f"- `{item['dataset']}`: {item.get('note', '')}")

    failures = [item for item in summary["results"] if item["status"] in {"failed", "blocked"}]
    if failures:
        lines.extend(["", "## Failure And Blocker Details", ""])
        for item in failures:
            lines.append(f"### {item['dataset']}")
            lines.append(f"- Status: `{item['status']}`")
            lines.append(f"- Note: {item.get('note', '')}")
            lines.append(f"- Artifact Dir: `{item.get('artifact_dir', '')}`")
            data = item.get("data", {})
            if data:
                lines.append(f"- Data Dir: `{data.get('data_dir', '')}`")
                lines.append(f"- Data Export Log: `{data.get('stdout', '')}`")
                lines.append(f"- Data Validation Log: `{data.get('validate_stdout', '')}`")
            lines.append("")

    return "\n".join(lines) + "\n"


def _escape(value: str) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _with_metric_notes(summary: dict) -> dict:
    if summary.get("metric_notes"):
        return summary
    enriched = dict(summary)
    metrics = {item.get("score_metric", "") for item in summary.get("results", [])}
    metrics.discard("")
    if metrics == {"wer"}:
        if _is_vosk_smoke_suite(summary):
            enriched["metric_notes"] = {
                "primary_metric": "WER is recorded for Vosk multilingual smoke outputs.",
                "wer_note": "Vosk smoke WER is computed by the adapter from hyp.txt and ref.txt; it is smoke evidence only, not migrated Kaldi backend parity evidence.",
                "cer_note": "CER is not expected for this suite unless a dataset explicitly requests it.",
                "kaldi_label_note": "Vosk smoke result lines use the %WER label for compatibility with ASR-test reports.",
            }
        elif _is_arabic_wer_suite(summary):
            enriched["metric_notes"] = {
                "primary_metric": "WER is the primary metric for Arabic word-tokenized validation after the Arabic/Buckwalter scoring contract is applied.",
                "wer_note": "Raw WER is read from Kaldi wer_* score files; FLEURS-ar quality reporting requires normalized Buckwalter re-scoring.",
                "cer_note": "CER is not expected for this suite unless a dataset explicitly requests it.",
                "kaldi_label_note": "Kaldi reports WER lines with the %WER label.",
            }
        else:
            enriched["metric_notes"] = {
                "primary_metric": "WER is the primary quality metric for word-tokenized English validation.",
                "wer_note": "Raw WER is read from Kaldi wer_* score files; FLEURS-en quality reporting requires normalized LibriSpeech-style re-scoring.",
                "cer_note": "CER is not expected for this suite unless a dataset explicitly requests it.",
                "kaldi_label_note": "Kaldi reports WER lines with the %WER label.",
            }
    elif metrics == {"cer"}:
        enriched["metric_notes"] = {
            "primary_metric": "CER is the primary quality metric for Chinese AISHELL-TDNN validation.",
            "wer_note": (
                "Chinese word-level WER can be very large because the reference text is not "
                "segmented into comparable word tokens; insertions may exceed the reference "
                "token count, so WER can be greater than 100%."
            ),
            "cer_note": (
                "CER is computed from the cer_* score files, whose references are character "
                "tokenized, for example test_filt.chars.txt."
            ),
            "kaldi_label_note": (
                "Kaldi uses compute-wer for both WER and CER scoring, so raw CER lines still "
                "start with %WER even though the file and report field are CER."
            ),
        }
    else:
        enriched["metric_notes"] = {
            "primary_metric": "Datasets use their manifest score_metric values.",
            "wer_note": "WER is read from Kaldi wer_* score files for word-tokenized datasets.",
            "cer_note": "CER is read from cer_* score files for character-tokenized datasets.",
            "kaldi_label_note": "Kaldi compute-wer output lines use the %WER label.",
        }
    return enriched


def _is_arabic_wer_suite(summary: dict) -> bool:
    if summary.get("suite") == "arabic-smoke":
        return True
    return any(
        item.get("model") == "mgb2_arabic" or item.get("adapter") == "mgb2_arabic"
        for item in summary.get("results", [])
    )


def _is_vosk_smoke_suite(summary: dict) -> bool:
    if summary.get("suite") == "multilingual-vosk-smoke":
        return True
    return any(
        item.get("validation_type") == "vosk_smoke_not_migrated_backend"
        for item in summary.get("results", [])
    )


def _none_label(value: object) -> str:
    return "none" if value is None else str(value)


def _bool_label(value: object) -> str:
    return "yes" if bool(value) else "no"


def _subset_label(run_options: dict) -> str:
    if run_options.get("subset"):
        return f"yes (max_utts={_none_label(run_options.get('max_utts'))})"
    return "no"
