"""Auditable offline ASR timing; no job/utterance or work/wall substitution."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re

MARKER = re.compile(
    r"ASR_TIMING\s+utterance=(\S+)\s+accepted_elapsed=([0-9.eE+-]+)\s+"
    r"output_elapsed=([0-9.eE+-]+)\s+latency_seconds=([0-9.eE+-]+)\s+frames=(\d+)"
)
BOUNDARY = "AcceptInput_to_ProcessOutputUtterance_decoder_output_ready_before_determinization"


def percentile(values, quantile):
    values = sorted(values)
    return values[max(0, math.ceil(quantile * len(values)) - 1)] if values else None


def _timestamp(value):
    # run.pl in this container emits UTC dates with one-second resolution.
    # Refuse unknown timezone conventions rather than silently using host TZ.
    try:
        return datetime.strptime(value, "%a %b %d %H:%M:%S UTC %Y").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def collect_decode_timing(*, backend, data_dir, artifact_dir=None):
    decode_dir = Path(backend["decode_dir"])
    data_dir = Path(data_dir)
    durations = {}
    invalid_durations = []
    for line in (data_dir / "utt2dur").read_text().splitlines():
        fields = line.split()
        try:
            utt, duration = fields[0], float(fields[1])
            if len(fields) != 2 or not math.isfinite(duration) or duration <= 0 or utt in durations:
                raise ValueError("invalid/duplicate duration")
            durations[utt] = duration
        except (IndexError, ValueError):
            invalid_durations.append(line)
    expected = set(durations)
    logs = sorted(decode_dir.glob("log/decode.*.log"))
    jobs, utterances = [], []
    malformed_markers = 0
    for log in logs:
        text = log.read_text(errors="replace")
        matches = list(MARKER.finditer(text))
        malformed_markers += text.count("ASR_TIMING utterance=") - len(matches)
        for match in matches:
            utt, accepted, output, latency, frames = match.groups()
            a, o, lat, dur = float(accepted), float(output), float(latency), durations.get(utt)
            # Kaldi's default stream precision is six significant digits.
            tolerance = max(0.00002, 0.00002 * max(abs(a), abs(o), abs(lat)))
            valid = (all(math.isfinite(v) for v in (a, o, lat)) and a >= 0 and o >= a
                     and lat >= 0 and abs((o - a) - lat) <= tolerance and dur is not None)
            utterances.append({"utterance": utt, "source_log": str(log), "accepted_elapsed_seconds": a,
                               "output_elapsed_seconds": o, "latency_seconds": lat, "audio_seconds": dur,
                               "frames": int(frames), "rtf": lat / dur if valid else None,
                               "matched_utt2dur": dur is not None, "valid": valid})
        # Batched nnet3 logs include the function name; standard
        # nnet3-latgen-faster-parallel logs do not.  Both markers denote the
        # same successful raw-lattice output event (the explicit ASR_TIMING
        # line above carries the per-utterance interval).
        ids = re.findall(r"(?:ProcessOutputUtterance\(\).*?)?Log-like per frame for utterance\s+(\S+)", text)
        accounting = re.findall(r"# Accounting:\s*time=([0-9.]+)", text)
        started = re.findall(r"^# Started at (.+)$", text, re.M)
        ended = re.findall(r"^# Ended \(code (\d+)\) at (.+?), elapsed time", text, re.M)
        start = _timestamp(started[-1]) if started else None
        end = _timestamp(ended[-1][1]) if ended else None
        elapsed = float(accounting[-1]) if accounting else None
        audio = sum(durations.get(u, 0) for u in ids)
        complete = bool(ended and ended[-1][0] == "0" and elapsed is not None and elapsed > 0
                        and ids and len(ids) == len(set(ids)) and set(ids) <= expected)
        jobs.append({"job": log.stem.split(".")[-1], "source_log": str(log), "wall_seconds": elapsed,
                     "start_epoch_seconds": start, "end_epoch_seconds": end, "complete": complete,
                     "exit_code": int(ended[-1][0]) if ended else None, "utterance_ids": ids,
                     "utterance_count": len(ids), "audio_seconds": audio,
                     "rtf": elapsed / audio if complete and audio > 0 else None,
                     "unmatched_utterances": sorted(set(ids) - expected)})
    counts = Counter(x["utterance"] for x in utterances)
    actual = set(counts)
    decoded_counts = Counter(u for j in jobs for u in j["utterance_ids"])
    missing, unexpected = sorted(expected - actual), sorted(actual - expected)
    duplicates = sorted(u for u, n in counts.items() if n != 1)
    invalid = [x["utterance"] for x in utterances if not x["valid"]]
    job_count_path = decode_dir / "num_jobs"
    requested_jobs = int(job_count_path.read_text().strip()) if job_count_path.is_file() else None
    jobs_complete = bool(jobs and all(x["complete"] for x in jobs)
                         and (requested_jobs is None or len(jobs) == requested_jobs)
                         and set(decoded_counts) == expected and all(n == 1 for n in decoded_counts.values())
                         and not invalid_durations)
    coverage_complete = bool(expected and jobs_complete and not (missing or unexpected or duplicates or invalid or malformed_markers))
    utt_values = [x["rtf"] for x in utterances if x["rtf"] is not None]
    job_values = [x["rtf"] for x in jobs if x["rtf"] is not None]
    utt_status = ("COMPLETE_PER_UTTERANCE" if coverage_complete else
                  "INCOMPLETE_NO_PER_UTTERANCE_TIMING" if not utterances else "INCOMPLETE_PER_UTTERANCE_COVERAGE")
    job_status = ("COMPLETE_JOB_LEVEL" if jobs_complete and len(job_values) >= 2
                  else "INCOMPLETE_JOB_COVERAGE" if not jobs_complete else "INCOMPLETE_INSUFFICIENT_JOB_SAMPLES")
    wall = None
    if jobs_complete and all(j["start_epoch_seconds"] is not None and j["end_epoch_seconds"] is not None for j in jobs):
        span = max(j["end_epoch_seconds"] for j in jobs) - min(j["start_epoch_seconds"] for j in jobs)
        if span > 0:
            wall = span
    first_events = []
    for job in jobs:
        u = min((x for x in utterances if x["source_log"] == job["source_log"] and x["valid"]),
                key=lambda x: x["output_elapsed_seconds"], default=None)
        if u:
            # Timer origin is NnetBatchDecoder construction, not process launch.
            first_events.append({"job": job["job"], "source_log": job["source_log"], "utterance": u["utterance"],
                                 "elapsed_seconds": u["output_elapsed_seconds"], "origin": "NnetBatchDecoder_timer"})
    result = {"schema_version": "2.0", "backend": backend.get("backend"), "decode_dir": str(decode_dir),
              "utt2dur": str(data_dir / "utt2dur"), "samples": jobs, "sample_count": len(jobs),
              "requested_job_count": requested_jobs, "utterance_samples": utterances,
              "utterance_sample_count": len(utterances), "expected_utterance_count": len(expected),
              "coverage": {"complete": coverage_complete, "jobs_complete": jobs_complete,
                           "missing_ids": missing, "unexpected_ids": unexpected, "duplicate_ids": duplicates,
                           "invalid_ids": invalid, "malformed_marker_count": malformed_markers,
                           "invalid_duration_rows": invalid_durations},
              "audio_seconds": sum(durations.values()), "decode_wall_seconds": wall,
              "decode_wall_status": "COMPLETE_JOB_TIMESTAMP_SPAN" if wall is not None else "INCOMPLETE_JOB_TIMESTAMP_SPAN",
              "wall_time_resolution_seconds": 1.0,
              "job_work_seconds": sum(j["wall_seconds"] or 0 for j in jobs),
              "rtf_p95": percentile(utt_values, .95) if coverage_complete else None,
              "rtf_p95_status": utt_status,
              "rtf_p95_reason": "Exact one-to-one utterance timing and duration coverage required; see coverage",
              "rtf_utterance_p95": percentile(utt_values, .95) if coverage_complete else None,
              "rtf_utterance_p95_status": utt_status, "rtf_utterance_p95_reason": "See coverage and timing_boundary",
              "rtf_utterance_p50": percentile(utt_values, .50) if coverage_complete else None,
              "rtf_job_p95": percentile(job_values, .95) if job_status == "COMPLETE_JOB_LEVEL" else None,
              "rtf_job_p95_status": job_status, "timing_boundary": BOUNDARY,
              "timing_excludes": ["feature extraction", "lattice determinization", "serialization", "caller delivery"],
              "percentile_method": "nearest_rank", "timing_source": "ASR_TIMING_and_UTC_job_log_timestamps",
              "first_decode_event": {"status": "OFFLINE_DECODER_TIMER_FIRST_RAW_LATTICE_PROXY" if first_events else "INCOMPLETE_NO_FIRST_DECODE_EVENT",
                                     "jobs": first_events, "online_ttff": None}}
    if artifact_dir is not None:
        path = Path(artifact_dir) / f"timing-{backend.get('backend', 'unknown')}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        result["timing_file"] = str(path)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def has_complete_decode_timing(decode_dir, data_dir):
    try:
        return collect_decode_timing(backend={"decode_dir": str(decode_dir)}, data_dir=data_dir)["coverage"]["complete"]
    except (OSError, ValueError, KeyError):
        return False
