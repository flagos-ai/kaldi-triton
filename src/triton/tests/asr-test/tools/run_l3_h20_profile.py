#!/usr/bin/env python3
"""Run and archive the L3 H20 ASR data-collection scenarios.

This is intentionally an orchestration/reporting layer around
``run-asr-test.py``.  It keeps CUDA and Triton in a deterministic serial
order, stores every child report/log, samples GPU memory, and emits the
fields required by section 6.3/6.4 of performance-test-plan.md.  Missing
model/data contracts are represented as INCOMPLETE blockers; no metric is
invented to make a scenario look successful.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform as py_platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[5]
RUN_ROOT_DEFAULT = Path("/opt/kaldi-runs/l3")
MANIFEST = ROOT / "src/triton/tests/asr-test/asr-test-case/asr-test-manifest.json"
RUNNER = ROOT / "src/triton/tests/asr-test/run-asr-test.py"
RUNTIME_BIN = ROOT / "tools" / "runtime-bin"


def _prepare_runtime_bin() -> Path:
    """Provide legacy command aliases required by Kaldi shell scripts.

    The isolated recipe workspaces execute several upstream Kaldi utilities
    through ``/usr/bin/env python``.  This host intentionally exposes only
    ``python3``.  Do not mutate ``/usr/bin`` or depend on a system-wide
    compatibility package; instead create a repository-local alias pointing
    at the exact interpreter running this orchestration process and prepend
    it to child-process ``PATH``.
    """

    RUNTIME_BIN.mkdir(parents=True, exist_ok=True)
    alias = RUNTIME_BIN / "python"
    target = Path(sys.executable).resolve()
    if alias.is_symlink() or alias.exists():
        try:
            if alias.resolve() == target:
                return RUNTIME_BIN
        except OSError:
            pass
        alias.unlink()
    alias.symlink_to(target)
    return RUNTIME_BIN


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _env_snapshot() -> dict:
    snap = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": py_platform.node(),
        "platform": py_platform.platform(),
        "python": sys.version,
        "cwd": str(Path.cwd()),
        "kaldi_root": str(ROOT),
        "manifest": str(MANIFEST),
    }
    try:
        snap["git_commit"] = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        snap["git_commit"] = None
    for cmd, key in [
        (["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], "gpu"),
        (["nsys", "--version"], "nsys"),
    ]:
        try:
            snap[key] = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=15).strip()
        except Exception as exc:
            snap[key] = f"unavailable: {exc}"
    try:
        import torch  # type: ignore
        snap["torch"] = torch.__version__
        snap["cuda_runtime"] = torch.version.cuda
    except Exception as exc:
        snap["torch"] = f"unavailable: {exc}"
    try:
        import triton  # type: ignore
        snap["triton"] = getattr(triton, "__version__", "unknown")
    except Exception as exc:
        snap["triton"] = f"unavailable: {exc}"
    return snap


def _gpu_count() -> int:
    try:
        text = subprocess.check_output(
            ["nvidia-smi", "-L"], text=True, stderr=subprocess.STDOUT, timeout=15
        )
        count = sum(1 for line in text.splitlines() if line.strip())
        if count:
            return count
    except Exception:
        pass
    return 1


def _sample_gpu(out: Path, stop: list[bool], interval: float = 0.5) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write("timestamp,gpu_index,name,memory_used_mib,memory_total_mib,utilization_gpu\n")
        while not stop[0]:
            try:
                text = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                     "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=10,
                )
                now = datetime.now(timezone.utc).isoformat()
                for line in text.splitlines():
                    f.write(f"{now},{line}\n")
                f.flush()
            except Exception:
                pass
            time.sleep(interval)


def _number_from_score(line: str | None) -> float | None:
    if not line:
        return None
    import re
    m = re.search(r"%WER\s+([0-9.]+)", line)
    return float(m.group(1)) if m else None


def _scenario_metrics(report: dict, scenario: str) -> dict:
    rows = []
    for item in report.get("results", []):
        perf = item.get("performance", {})
        for backend in item.get("backend_results", []):
            bp = backend.get("performance", {})
            metric = dict(bp)
            metric.update({
                "dataset": item.get("dataset"),
                "backend": backend.get("backend"),
                "status": backend.get("status"),
                "cer": _number_from_score(backend.get("best_cer")),
                "wer": _number_from_score(backend.get("best_wer")),
            })
            rows.append(metric)
    by_backend: dict[str, list[dict]] = {}
    for row in rows:
        by_backend.setdefault(str(row.get("backend")), []).append(row)
    out = {
        "scenario": scenario,
        "rows": rows,
        "backend": {},
        # These fields intentionally exist even when the model contract is
        # blocked.  A missing value means INCOMPLETE, never zero or a guessed
        # result.
        "total_audio_hours": None,
        "wall_time_hours": None,
        "rtf_mean": None,
        "rtf_p95": None,
        "cer_percent": None,
        "cer_cuda_percent": None,
        "cer_delta_abs": None,
        "wer_percent": None,
        "wer_cuda_percent": None,
        "wer_delta_abs": None,
        "thr_hours_per_hour": None,
        "thr_cuda_hours_per_hour": None,
        "thr_t_c_ratio": None,
        "gpu_mem_peak_mib": None,
        "num_jobs": report.get("execution", {}).get("nj"),
        "kaldi_version": None,
        "triton_version": None,
    }
    for backend, vals in by_backend.items():
        good = [v for v in vals if v.get("status") in {"passed", "cached"}]
        rtf = [float(v["rtf"]) for v in good if v.get("rtf") is not None]
        thr = [float(v["throughput_hours_per_hour"]) for v in good if v.get("throughput_hours_per_hour") is not None]
        wall = [float(v["wall_time_seconds"]) for v in good if v.get("wall_time_seconds") is not None]
        audio = [float(v["total_audio_seconds"]) for v in good if v.get("total_audio_seconds") is not None]
        p95 = [float(v["rtf_p95"]) for v in good if v.get("rtf_p95") is not None]
        samples = sum(int(v.get("timing_sample_count", 0) or 0) for v in good)
        out["backend"][backend] = {
            "status": "PROFILED" if good else "INCOMPLETE",
            "total_audio_hours": sum(audio) / 3600 if audio else None,
            "wall_time_hours": sum(wall) / 3600 if wall else None,
            "thr_hours_per_hour": (sum(audio) / sum(wall)) if audio and sum(wall) > 0 else None,
            "rtf_mean": mean(rtf) if rtf else None,
            "rtf_p95": max(p95) if p95 else None,
            "timing_sample_count": samples,
            "rtf_p95_status": "COMPLETE" if p95 and samples >= 2 else "INCOMPLETE_INSUFFICIENT_JOB_SAMPLES",
            "num_jobs": report.get("execution", {}).get("nj"),
            "cer_percent": mean([v["cer"] for v in good if v.get("cer") is not None]) if any(v.get("cer") is not None for v in good) else None,
            "wer_percent": mean([v["wer"] for v in good if v.get("wer") is not None]) if any(v.get("wer") is not None for v in good) else None,
        }
    c = out["backend"].get("cuda", {})
    t = out["backend"].get("triton", {})
    out["total_audio_hours"] = max(
        [v.get("total_audio_hours") for v in out["backend"].values() if v.get("total_audio_hours") is not None],
        default=None,
    )
    out["wall_time_hours"] = None
    out["rtf_mean"] = None
    out["cer_percent"] = t.get("cer_percent")
    out["cer_cuda_percent"] = c.get("cer_percent")
    out["wer_percent"] = t.get("wer_percent")
    out["wer_cuda_percent"] = c.get("wer_percent")
    out["thr_hours_per_hour"] = t.get("thr_hours_per_hour")
    out["thr_cuda_hours_per_hour"] = c.get("thr_hours_per_hour")
    out["comparison"] = {
        "cer_delta_abs": (abs(t["cer_percent"] - c["cer_percent"])
                          if t.get("cer_percent") is not None and c.get("cer_percent") is not None else None),
        "wer_delta_abs": (abs(t["wer_percent"] - c["wer_percent"])
                          if t.get("wer_percent") is not None and c.get("wer_percent") is not None else None),
        "thr_t_c_ratio": (t["thr_hours_per_hour"] / c["thr_hours_per_hour"]
                          if t.get("thr_hours_per_hour") and c.get("thr_hours_per_hour") else None),
    }
    out["cer_delta_abs"] = out["comparison"]["cer_delta_abs"]
    out["wer_delta_abs"] = out["comparison"]["wer_delta_abs"]
    out["thr_t_c_ratio"] = out["comparison"]["thr_t_c_ratio"]
    # At scenario level, expose the Triton aggregate as the primary
    # end-to-end value (the same backend used for the T/C numerator).  The
    # per-backend values remain available under ``backend`` and the raw
    # dataset rows.  Keeping these fields populated is important because
    # section 6.3 requires wall time and RTF in the top-level record too.
    if t:
        out["wall_time_hours"] = t.get("wall_time_hours")
        out["rtf_mean"] = t.get("rtf_mean")
        out["rtf_p95"] = t.get("rtf_p95")
    return out


def run_scenario(run_dir: Path, scenario: str, extra: list[str], env: dict[str, str]) -> dict:
    scenario_dir = run_dir / scenario
    scenario_dir.mkdir(parents=True, exist_ok=True)
    child_id = f"{scenario}-{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    child_root = scenario_dir / "asr-run"
    cmd = [
        sys.executable, str(RUNNER), "--manifest", str(MANIFEST), "--platform", "nvidia",
        "--backend", "both", "--kaldi-root", str(ROOT), "--output-root", str(child_root),
        "--run-id", child_id, "--perf-no-gate", "--cmd", "local/run_gpu_balanced.pl", *extra,
    ]
    stdout = scenario_dir / "runner.stdout.log"
    stderr = scenario_dir / "runner.stderr.log"
    stop = [False]
    sampler = None
    sampler_log = scenario_dir / "gpu-memory.csv"
    import threading
    sampler = threading.Thread(target=_sample_gpu, args=(sampler_log, stop), daemon=True)
    sampler.start()
    started = time.monotonic()
    with stdout.open("w", encoding="utf-8") as so, stderr.open("w", encoding="utf-8") as se:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=so, stderr=se)
    stop[0] = True
    sampler.join(timeout=3)
    duration = time.monotonic() - started
    child_summary = child_root / child_id / "summary.json"
    report = json.loads(child_summary.read_text(encoding="utf-8")) if child_summary.is_file() else {
        "counts": {}, "results": [], "execution": {}, "missing_report": str(child_summary)
    }
    metrics = _scenario_metrics(report, scenario)
    metrics["child_counts"] = report.get("counts", {})
    metrics["dataset_statuses"] = [
        {
            "dataset": item.get("dataset"),
            "status": item.get("status"),
            "note": item.get("note", ""),
        }
        for item in report.get("results", [])
    ]
    metrics["blockers"] = [
        {
            "dataset": item.get("dataset"),
            "status": item.get("status"),
            "note": item.get("note", ""),
        }
        for item in report.get("results", [])
        if item.get("status") in {"blocked", "failed"}
    ]
    # Audio duration is a data-side metric and can be computed even if the
    # model bundle blocks decode.  This is useful for explaining exactly what
    # the attempted scenario covered without turning it into a performance
    # result.
    duration_seconds = 0.0
    for item in report.get("results", []):
        data_dir = Path(str(item.get("data", {}).get("data_dir", "")))
        utt2dur = data_dir / "utt2dur"
        if not utt2dur.is_file():
            continue
        limit = item.get("run_options", {}).get("max_utts")
        count = 0
        for line in utt2dur.read_text(encoding="utf-8", errors="replace").splitlines():
            if limit is not None and count >= int(limit):
                break
            parts = line.split()
            if len(parts) >= 2:
                try:
                    duration_seconds += float(parts[1])
                    count += 1
                except ValueError:
                    pass
    if duration_seconds > 0:
        metrics["total_audio_hours"] = duration_seconds / 3600.0
    # One peak value per GPU over the scenario; this is an explicit process
    # scope and is never silently presented as decode-only when preparation ran.
    peaks: dict[str, int] = {}
    if sampler_log.is_file():
        for line in sampler_log.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split(",")
            if len(parts) >= 6:
                try:
                    idx, used = parts[1], int(float(parts[3]))
                    peaks[idx] = max(peaks.get(idx, 0), used)
                except ValueError:
                    pass
    decoded = any(
        value.get("status") == "PROFILED" for value in metrics.get("backend", {}).values()
    )
    metrics["gpu_mem_peak_mib"] = max(peaks.values()) if peaks and decoded else None
    metrics["gpu_mem_peak_observed_mib"] = max(peaks.values()) if peaks else None
    metrics["gpu_mem_peak_scope"] = "whole-run (prepare+decode)"
    metrics["returncode"] = proc.returncode
    metrics["duration_seconds"] = duration
    metrics["child_summary"] = str(child_summary)
    metrics["stdout"] = str(stdout)
    metrics["stderr"] = str(stderr)
    return metrics


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", default=str(RUN_ROOT_DEFAULT))
    p.add_argument("--run-id", default=None)
    p.add_argument("--quick", action="store_true", help="Use 100-utterance single stream and 100-utterance batch smoke.")
    p.add_argument("--skip-batch", action="store_true")
    p.add_argument("--english", action="store_true", help="Also run the English native CUDA/Triton batch set.")
    args = p.parse_args()
    run_id = args.run_id or f"h20-l3-{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(args.run_root).resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    runtime_bin = _prepare_runtime_bin()
    env["PATH"] = ":".join([
        str(runtime_bin),
        "/opt/kaldi-resources/flac-runtime/usr/bin",
        str(ROOT / "tools/openfst163/bin"), env.get("PATH", ""),
    ])
    env["LD_LIBRARY_PATH"] = ":".join([
        "/opt/kaldi-resources/flac-runtime/usr/lib/x86_64-linux-gnu",
        "/opt/kaldi-resources/libsndfile-runtime/usr/lib/x86_64-linux-gnu",
        "/opt/kaldi-resources/lib", env.get("LD_LIBRARY_PATH", ""),
    ])
    # The Kaldi GPU decoder chooses the device with the most free memory.
    # During a multi-job decode this is racy: several jobs can select the same
    # H20 and collectively exhaust it.  The per-workspace runner assigns JOBs
    # round-robin through the visible devices to keep one heavy decoder per GPU.
    env["KALDI_RUN_GPU_COUNT"] = str(_gpu_count())
    env_snapshot = _env_snapshot()
    env_snapshot["runtime_bin"] = str(runtime_bin)
    env_snapshot["python_alias"] = str(runtime_bin / "python")
    env_snapshot["python_alias_target"] = str(Path(sys.executable).resolve())
    (run_dir / "environment.json").write_text(json.dumps(env_snapshot, ensure_ascii=False, indent=2) + "\n")
    shutil.copy2(MANIFEST, run_dir / "manifest.json")
    scenarios = []
    # Section 6.2.1: exactly the prescribed 100 utterance single-stream
    # shape.  The runner executes CUDA first and Triton second.
    scenarios.append(run_scenario(
        run_dir, "single_stream_online",
        ["--dataset", "aishell1", "--nj", "1", "--max-utts", "100", "--perf-mode", "rtf"],
        env,
    ))
    if not args.skip_batch:
        # Section 6.2.2: AISHELL and LibriSpeech batch shape.  --quick keeps
        # the same ordered backend/data contract while bounding a smoke run.
        batch_args = ["--dataset", "aishell1", "--dataset", "librispeech-test-clean",
                      "--nj", "32", "--perf-mode", "throughput"]
        if args.quick:
            batch_args += ["--max-utts", "100"]
        scenarios.append(run_scenario(run_dir, "batch_offline", batch_args, env))
    if args.english:
        scenarios.append(run_scenario(
            run_dir,
            "english_batch_offline",
            ["--suite", "english-smoke", "--nj", "32", "--perf-mode", "throughput"],
            env,
        ))
    summary = {
        "status": "PROFILED" if all(
            any(v.get("status") == "PROFILED" for v in s.get("backend", {}).values())
            for s in scenarios
        ) else "INCOMPLETE",
        "platform": "nvidia-h20",
        "backend_order": ["cuda", "triton"],
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "performance_plan": "/opt/shared-kaldi/performance-test-plan.md",
        "required_fields": ["total_audio_hours", "wall_time_hours", "thr_hours_per_hour",
                            "rtf_mean", "rtf_p95", "cer_percent", "cer_cuda_percent",
                            "cer_delta_abs", "wer_percent", "wer_cuda_percent",
                            "wer_delta_abs", "gpu_mem_peak_mib", "num_jobs",
                            "kaldi_version", "triton_version"],
        "environment": str(run_dir / "environment.json"),
        "scenarios": scenarios,
        "blockers": [
            "gpu_mem_peak_mib is whole-run scope (prepare+decode); decode-only peak requires a future adapter hook.",
        ],
        "threshold_evaluation": "NOT_APPLIED (摸底 baseline; no formal PASS/WARN/FAIL)",
    }
    env_snapshot = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    for scenario in summary["scenarios"]:
        scenario["kaldi_version"] = env_snapshot.get("git_commit")
        scenario["triton_version"] = env_snapshot.get("triton")
        scenario["cer_cuda_percent"] = scenario.get("backend", {}).get("cuda", {}).get("cer_percent")
        scenario["wer_cuda_percent"] = scenario.get("backend", {}).get("cuda", {}).get("wer_percent")
        for blocker in scenario.get("blockers", []):
            summary["blockers"].append(
                f"{scenario['scenario']}/{blocker.get('dataset')}: {blocker.get('note')}"
            )
        if any(
            value.get("rtf_p95_status") != "COMPLETE"
            for value in scenario.get("backend", {}).values()
            if value.get("status") == "PROFILED"
        ):
            summary["blockers"].append(
                f"{scenario['scenario']}/rtf_p95: INCOMPLETE_INSUFFICIENT_JOB_SAMPLES"
            )
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    lines = [
        "# H20 L3 ASR Performance Baseline",
        "",
        f"- Run: `{run_id}`",
        "- Platform: NVIDIA H20",
        "- Backend execution order: CUDA → Triton (serial)",
        "- Evaluation: PROFILED/INCOMPLETE only; formal thresholds not applied.",
        "",
        "| Scenario | CUDA status | Triton status | CUDA THR | Triton THR | T/C | CER Δ | WER Δ | GPU peak MiB |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in scenarios:
        b, t, c = s.get("backend", {}), s.get("backend", {}).get("triton", {}), s.get("backend", {}).get("cuda", {})
        def val(x, k):
            return "-" if x.get(k) is None else f"{x[k]:.6g}"
        lines.append(f"| {s['scenario']} | {c.get('status','INCOMPLETE')} | {t.get('status','INCOMPLETE')} | {val(c,'thr_hours_per_hour')} | {val(t,'thr_hours_per_hour')} | {val(s.get('comparison',{}),'thr_t_c_ratio')} | {val(s.get('comparison',{}),'cer_delta_abs')} | {val(s.get('comparison',{}),'wer_delta_abs')} | {s.get('gpu_mem_peak_mib','-')} |")
    lines += ["", "## Blockers / limitations", ""] + [f"- {x}" for x in summary["blockers"]]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    checksums = run_dir / "checksums"
    checksums.mkdir(parents=True, exist_ok=True)
    checksum_lines = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path.parent == checksums:
            continue
        checksum_lines.append(f"{_sha256(path)}  {path.relative_to(run_dir)}")
    (checksums / "SHA256SUMS").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir), "summary": str(run_dir / "summary.json"),
                      "report": str(run_dir / "report.md")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
