#!/usr/bin/env python3
"""Export the bundled AISHELL CSV fixture to a Kaldi data directory."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tempfile
import wave
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def _field(row: dict[str, str], *names: str) -> str:
    lower = {str(k).strip().lower(): str(v or "").strip() for k, v in row.items()}
    for name in names:
        if lower.get(name.lower()):
            return lower[name.lower()]
    return ""


def _duration(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return None


def main() -> int:
    args = parse_args()
    csv_path, root = Path(args.csv).resolve(), Path(args.root).resolve()
    data_out = Path(args.data_dir).resolve()
    if not csv_path.is_file():
        raise SystemExit(f"missing CSV: {csv_path}")
    if data_out.exists() and not args.overwrite:
        raise SystemExit(f"data directory exists (use --overwrite): {data_out}")
    tmp = Path(tempfile.mkdtemp(prefix=f".{data_out.name}.", dir=data_out.parent))
    wav_lines, text_lines, utt2spk_lines, utt2dur_lines = [], [], [], []
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                raw_path = _field(row, "audio", "audio_path", "path", "wav", "file", "filename")
                if not raw_path:
                    raise SystemExit(f"row {idx + 2}: no audio path column")
                audio = Path(raw_path)
                if not audio.is_absolute():
                    audio = root / audio
                audio = audio.resolve()
                if not audio.is_file():
                    # Some fixtures store a nested root in the CSV.
                    alt = root / Path(raw_path).name
                    if alt.is_file():
                        audio = alt.resolve()
                    else:
                        raise SystemExit(f"row {idx + 2}: missing audio {audio}")
                utt = _field(row, "utt", "utt_id", "id", "key", "name") or audio.stem
                speaker = _field(row, "speaker", "speaker_id", "spk", "client_id") or utt.rsplit("-", 1)[0]
                text = _field(row, "text", "transcript", "sentence", "reference_text", "label")
                wav_lines.append(f"{utt} {audio}")
                text_lines.append(f"{utt} {' '.join(text.split())}".rstrip())
                utt2spk_lines.append(f"{utt} {speaker}")
                dur = _duration(audio)
                if dur is not None:
                    utt2dur_lines.append(f"{utt} {dur:.9f}")
        for name, lines in [("wav.scp", wav_lines), ("text", text_lines), ("utt2spk", utt2spk_lines), ("utt2dur", utt2dur_lines)]:
            (tmp / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        by_spk: dict[str, list[str]] = {}
        for line in utt2spk_lines:
            utt, spk = line.split(maxsplit=1)
            by_spk.setdefault(spk, []).append(utt)
        (tmp / "spk2utt").write_text(
            "\n".join(f"{spk} {' '.join(v)}" for spk, v in sorted(by_spk.items())) + "\n",
            encoding="utf-8",
        )
        (tmp / "export.json").write_text(json.dumps({
            "csv": str(csv_path), "root": str(root), "num_utts": len(wav_lines)
        }, indent=2) + "\n", encoding="utf-8")
        if data_out.exists():
            shutil.rmtree(data_out)
        os.replace(tmp, data_out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"exported {len(wav_lines)} utterances to {data_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
