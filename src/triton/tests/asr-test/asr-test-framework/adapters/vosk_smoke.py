"""Vosk multilingual smoke adapter for Kaldi data-dir inputs.

This adapter is smoke coverage only. It does not exercise the migrated Kaldi
cuda/triton backend path and must not be counted as backend parity evidence.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
import wave
from pathlib import Path


REQUIRED_MODEL_PATH_GROUPS = [
    ("am/final.mdl", "final.mdl"),
    ("conf/mfcc.conf", "mfcc.conf"),
    ("graph/HCLr.fst", "HCLr.fst"),
    ("graph/Gr.fst", "Gr.fst"),
]


def run_dataset(
    *,
    dataset: dict,
    model: dict,
    data_dir: Path,
    kaldi_root: Path,
    artifact_dir: Path,
    backends: list[str],
    nj: int,
    cmd_runner: str,
    max_utts: int | None,
    timeout: int | None,
    base_env: dict[str, str],
    resume: bool,
) -> dict:
    del kaldi_root, backends, nj, cmd_runner, timeout, base_env

    manifest_path = _manifest_path(model)
    manifest = _load_manifest(manifest_path)
    if manifest is None:
        return _blocked(f"Vosk model manifest is missing or invalid: {manifest_path}", manifest_path=manifest_path)

    entry = _entry_for_dataset(manifest, dataset["name"])
    if entry is None:
        return _blocked(f"Vosk manifest has no model entry for dataset: {dataset['name']}", manifest_path=manifest_path)
    if str(entry.get("status", "")).startswith("blocked"):
        return _blocked(
            f"Vosk model entry is blocked: {entry.get('status')}",
            manifest_path=manifest_path,
            model_entry=entry,
        )

    model_dir = Path(str(entry.get("model_dir", ""))).expanduser()
    if not model_dir.is_absolute():
        model_dir = manifest_path.parent / model_dir
    missing = _missing_model_path_groups(model_dir)
    if missing:
        return _blocked(
            "Vosk model is missing required paths: " + ", ".join(str(model_dir / rel) for rel in missing),
            manifest_path=manifest_path,
            model_entry=entry,
            model_dir=model_dir,
        )

    try:
        import vosk  # type: ignore
    except Exception as exc:
        return _blocked(
            f"Python Vosk API is not available: {exc}",
            manifest_path=manifest_path,
            model_entry=entry,
            model_dir=model_dir,
        )

    decode_dir = artifact_dir / "vosk"
    score_dir = decode_dir / "score_wer"
    result_path = score_dir / "result.txt"
    hyp_path = decode_dir / "hyp.txt"
    ref_path = decode_dir / "ref.txt"
    jsonl_path = decode_dir / "decode.jsonl"
    if resume and result_path.is_file() and result_path.stat().st_size > 0:
        best_wer = result_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[0]
        backend_result = _backend_result(
            status="cached",
            duration=0.0,
            decode_dir=decode_dir,
            best_wer=best_wer,
            note="completed Vosk smoke reused by --resume",
        )
        return _passed_result("Vosk smoke reused by --resume", manifest_path, entry, model_dir, backend_result)

    try:
        records = _load_records(data_dir, max_utts)
    except Exception as exc:
        return {
            "status": "failed",
            "note": f"failed to read Kaldi data-dir for Vosk smoke: {exc}",
            "model_manifest": str(manifest_path),
            "model_entry": entry,
            "model_bundle": str(model_dir),
            "backend_results": [],
            "comparison": _not_applicable_comparison(),
        }

    decode_dir.mkdir(parents=True, exist_ok=True)
    score_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    failures: list[str] = []
    hypotheses: list[tuple[str, str]] = []
    references: list[tuple[str, str]] = []

    vosk.SetLogLevel(-1)
    recognizer_model = vosk.Model(str(model_dir))
    with jsonl_path.open("w", encoding="utf-8") as jsonl:
        for record in records:
            utt, wav_spec, ref = record["utt"], record["wav"], record["text"]
            try:
                hyp = _recognize(vosk, recognizer_model, wav_spec)
            except Exception as exc:
                failures.append(f"{utt}: {exc}")
                hyp = ""
            hypotheses.append((utt, hyp))
            references.append((utt, ref))
            jsonl.write(
                json.dumps(
                    {"utt": utt, "wav": wav_spec, "text": hyp, "reference": ref},
                    ensure_ascii=False,
                )
                + "\n"
            )

    _write_text(hyp_path, hypotheses)
    _write_text(ref_path, references)
    wer_line = _score_wer(references, hypotheses)
    result_path.write_text(wer_line + "\n", encoding="utf-8")

    duration = time.monotonic() - start
    if failures:
        failure_log = decode_dir / "decode.failures.txt"
        failure_log.write_text("\n".join(failures) + "\n", encoding="utf-8")
        backend_result = _backend_result(
            status="failed",
            duration=duration,
            decode_dir=decode_dir,
            best_wer=wer_line,
            note=f"{len(failures)} utterance(s) failed; see {failure_log}",
        )
        return {
            "status": "failed",
            "note": backend_result["note"],
            "model_manifest": str(manifest_path),
            "model_entry": entry,
            "model_bundle": str(model_dir),
            "backend_results": [backend_result],
            "comparison": _not_applicable_comparison(),
        }

    backend_result = _backend_result(
        status="passed",
        duration=duration,
        decode_dir=decode_dir,
        best_wer=wer_line,
        note="Vosk smoke completed; not migrated Kaldi backend validation",
    )
    return _passed_result("Vosk smoke completed", manifest_path, entry, model_dir, backend_result)


def _manifest_path(model: dict) -> Path:
    raw = model.get("manifest_path") or model.get("model_index") or "manifest.json"
    path = Path(str(raw)).expanduser()
    if path.is_absolute():
        return path
    bundle_dir = Path(str(model.get("bundle_dir", ""))).expanduser()
    return (bundle_dir / path).resolve()


def _load_manifest(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _entry_for_dataset(manifest: dict, dataset_name: str) -> dict | None:
    entries = manifest.get("models", manifest.get("entries", []))
    if isinstance(entries, dict):
        entries = list(entries.values())
    for entry in entries:
        if isinstance(entry, dict) and entry.get("dataset") == dataset_name:
            return entry
    return None


def _missing_model_path_groups(model_dir: Path) -> list[str]:
    missing = []
    for group in REQUIRED_MODEL_PATH_GROUPS:
        if not any((model_dir / rel).exists() for rel in group):
            missing.append(" or ".join(group))
    return missing


def _load_records(data_dir: Path, max_utts: int | None) -> list[dict]:
    wavs = _read_key_value(data_dir / "wav.scp")
    texts = _read_key_value(data_dir / "text")
    ordered_utts = list(wavs)
    if max_utts is not None:
        if max_utts <= 0:
            raise ValueError("--max-utts must be positive")
        ordered_utts = ordered_utts[:max_utts]
    records = []
    for utt in ordered_utts:
        if utt not in texts:
            raise ValueError(f"missing reference text for utterance: {utt}")
        records.append({"utt": utt, "wav": wavs[utt], "text": texts[utt]})
    if not records:
        raise ValueError(f"no utterances found in {data_dir}")
    return records


def _read_key_value(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"malformed line in {path}: {line}")
        result[parts[0]] = parts[1]
    return result


def _recognize(vosk_module, model, wav_spec: str) -> str:
    with _open_wave(wav_spec) as wf:
        if wf.getnchannels() != 1:
            raise ValueError(f"expected mono wav, got {wf.getnchannels()} channels")
        if wf.getsampwidth() != 2:
            raise ValueError(f"expected 16-bit PCM wav, got sample width {wf.getsampwidth()}")
        recognizer = vosk_module.KaldiRecognizer(model, wf.getframerate())
        recognizer.SetWords(False)
        while True:
            data = wf.readframes(4000)
            if not data:
                break
            recognizer.AcceptWaveform(data)
        result = json.loads(recognizer.FinalResult())
    return str(result.get("text", "")).strip()


def _open_wave(wav_spec: str):
    spec = wav_spec.strip()
    if spec.endswith("|"):
        command = spec[:-1].strip()
        proc = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE)
        if proc.stdout is None:
            raise RuntimeError(f"failed to open wav command: {command}")
        return _WaveCommand(proc)
    return wave.open(spec, "rb")


class _WaveCommand:
    def __init__(self, proc: subprocess.Popen):
        self.proc = proc
        self.wave = wave.open(proc.stdout, "rb")

    def __enter__(self):
        return self.wave

    def __exit__(self, exc_type, exc, tb):
        self.wave.close()
        returncode = self.proc.wait()
        if returncode != 0 and exc_type is None:
            raise RuntimeError(f"wav command failed with exit code {returncode}")
        return False


def _write_text(path: Path, rows: list[tuple[str, str]]) -> None:
    path.write_text("".join(f"{utt} {text}\n" for utt, text in rows), encoding="utf-8")


def _score_wer(references: list[tuple[str, str]], hypotheses: list[tuple[str, str]]) -> str:
    hyp_by_utt = {utt: text for utt, text in hypotheses}
    substitutions = insertions = deletions = reference_words = 0
    for utt, ref_text in references:
        ref = _tokens(ref_text)
        hyp = _tokens(hyp_by_utt.get(utt, ""))
        s, i, d = _edit_counts(ref, hyp)
        substitutions += s
        insertions += i
        deletions += d
        reference_words += len(ref)
    errors = substitutions + insertions + deletions
    wer = 0.0 if reference_words == 0 else 100.0 * errors / reference_words
    return (
        f"%WER {wer:.2f} [ {errors} / {reference_words}, "
        f"{insertions} ins, {deletions} del, {substitutions} sub ]"
    )


def _tokens(text: str) -> list[str]:
    text = re.sub(r"[^\w\s']", " ", text.lower(), flags=re.UNICODE)
    return [token for token in text.split() if token]


def _edit_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    costs: list[list[tuple[int, int, int, int]]] = [[(0, 0, 0, 0) for _ in range(len(hyp) + 1)] for _ in range(len(ref) + 1)]
    for i in range(1, len(ref) + 1):
        prev = costs[i - 1][0]
        costs[i][0] = (prev[0] + 1, prev[1], prev[2], prev[3] + 1)
    for j in range(1, len(hyp) + 1):
        prev = costs[0][j - 1]
        costs[0][j] = (prev[0] + 1, prev[1] + 1, prev[2], prev[3])
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            if ref[i - 1] == hyp[j - 1]:
                match = costs[i - 1][j - 1]
            else:
                prev = costs[i - 1][j - 1]
                match = (prev[0] + 1, prev[1], prev[2] + 1, prev[3])
            prev_ins = costs[i][j - 1]
            ins = (prev_ins[0] + 1, prev_ins[1] + 1, prev_ins[2], prev_ins[3])
            prev_del = costs[i - 1][j]
            delete = (prev_del[0] + 1, prev_del[1], prev_del[2], prev_del[3] + 1)
            costs[i][j] = min(match, ins, delete, key=lambda item: (item[0], item[1] + item[3], item[2]))
    _, ins, sub, delete = costs[len(ref)][len(hyp)]
    return sub, ins, delete


def _backend_result(*, status: str, duration: float, decode_dir: Path, best_wer: str, note: str) -> dict:
    return {
        "backend": "vosk",
        "status": status,
        "duration": duration,
        "returncode": 0 if status in {"passed", "cached"} else 1,
        "stdout": "",
        "stderr": "",
        "decode_dir": str(decode_dir),
        "best_wer": best_wer,
        "best_cer": "",
        "resume_reused": status == "cached",
        "note": note,
    }


def _passed_result(note: str, manifest_path: Path, entry: dict, model_dir: Path, backend_result: dict) -> dict:
    return {
        "status": "passed",
        "note": note + "; Vosk is not migrated Kaldi cuda/triton backend validation",
        "model_manifest": str(manifest_path),
        "model_entry": entry,
        "model_bundle": str(model_dir),
        "backend_results": [backend_result],
        "comparison": _not_applicable_comparison(),
    }


def _blocked(note: str, *, manifest_path: Path, model_entry: dict | None = None, model_dir: Path | None = None) -> dict:
    return {
        "status": "blocked",
        "note": f"{note} (contract)",
        "model_manifest": str(manifest_path),
        "model_entry": model_entry or {},
        "model_bundle": str(model_dir or ""),
        "backend_results": [],
        "comparison": _not_applicable_comparison(),
    }


def _not_applicable_comparison() -> dict:
    return {
        "status": "passed",
        "invariant": "not_applicable_not_migrated_backend",
        "note": "Vosk smoke has a single non-migrated backend and is excluded from cuda/triton parity statistics.",
    }
