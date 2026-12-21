#!/usr/bin/env python3
"""Export the repository's LMDB ASR datasets to a Kaldi data directory.

The dataset format is deliberately small and self describing: ``meta.json``
contains the utterance metadata and each ``data_*.lmdb`` stores the encoded
audio bytes under the utterance id key.  This exporter never mutates the
source dataset and writes a deterministic, atomically replaceable data dir.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import lmdb


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def _open_lmdb(path: Path) -> lmdb.Environment:
    # Most archives contain a single LMDB file (subdir=False); accepting a
    # directory as well makes the exporter work with standard LMDB layouts.
    return lmdb.open(str(path), readonly=True, lock=False, subdir=path.is_dir(),
                     readahead=False, max_readers=512)


def main() -> int:
    args = parse_args()
    source = Path(args.dataset_dir).resolve()
    data_out = Path(args.data_dir).resolve()
    audio_out = Path(args.audio_dir).resolve()
    meta_path = source / "meta.json"
    if not meta_path.is_file():
        raise SystemExit(f"missing metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    samples = meta.get("samples", {})
    if not isinstance(samples, dict) or not samples:
        raise SystemExit(f"metadata has no samples: {meta_path}")
    if data_out.exists() and not args.overwrite:
        raise SystemExit(f"data directory exists (use --overwrite): {data_out}")
    if audio_out.exists() and not args.overwrite:
        raise SystemExit(f"audio directory exists (use --overwrite): {audio_out}")

    parent = data_out.parent
    parent.mkdir(parents=True, exist_ok=True)
    audio_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_data = Path(tempfile.mkdtemp(prefix=f".{data_out.name}.", dir=parent))
    tmp_audio = Path(tempfile.mkdtemp(prefix=f".{audio_out.name}.", dir=audio_out.parent))
    envs: dict[int, lmdb.Environment] = {}
    try:
        for item in meta.get("shards", []):
            sid = int(item["shard_id"])
            envs[sid] = _open_lmdb(source / item["file"])

        wav_lines: list[str] = []
        text_lines: list[str] = []
        utt2spk_lines: list[str] = []
        utt2dur_lines: list[str] = []
        seen: set[str] = set()
        for utt, info in sorted(samples.items()):
            if utt in seen:
                raise SystemExit(f"duplicate utterance id: {utt}")
            seen.add(utt)
            sid = int(info.get("shard_id", 0))
            if sid not in envs:
                raise SystemExit(f"missing shard {sid} for {utt}")
            with envs[sid].begin() as txn:
                raw = txn.get(utt.encode("utf-8"))
            if raw is None:
                raise SystemExit(f"missing LMDB value for {utt} in shard {sid}")
            fmt = str(info.get("format", "wav")).lower()
            ext = ".flac" if fmt == "flac" else ".wav"
            audio_path = tmp_audio / f"{utt}{ext}"
            final_audio_path = audio_out / f"{utt}{ext}"
            audio_path.write_bytes(raw)
            # Kaldi accepts a shell command in wav.scp.  Keeping FLAC encoded
            # avoids a lossy or tool-dependent conversion at export time.
            if ext == ".flac":
                wav_spec = f"flac -c -d -s {final_audio_path} |"
            else:
                wav_spec = str(final_audio_path)
            wav_lines.append(f"{utt} {wav_spec}")
            text = " ".join(str(info.get("reference_text", "")).split())
            text_lines.append(f"{utt} {text}".rstrip())
            speaker = str(info.get("speaker_id") or utt.rsplit("-", 1)[0])
            utt2spk_lines.append(f"{utt} {speaker}")
            if info.get("duration") is not None:
                utt2dur_lines.append(f"{utt} {float(info['duration']):.9f}")

        # Stable ordering makes run-to-run manifests and hashes reproducible.
        for path, lines in [
            (tmp_data / "wav.scp", wav_lines),
            (tmp_data / "text", text_lines),
            (tmp_data / "utt2spk", utt2spk_lines),
            (tmp_data / "utt2dur", utt2dur_lines),
        ]:
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        by_spk: dict[str, list[str]] = {}
        for line in utt2spk_lines:
            utt, spk = line.split(maxsplit=1)
            by_spk.setdefault(spk, []).append(utt)
        (tmp_data / "spk2utt").write_text(
            "\n".join(f"{spk} {' '.join(utts)}" for spk, utts in sorted(by_spk.items())) + "\n",
            encoding="utf-8",
        )
        (tmp_data / "export.json").write_text(json.dumps({
            "dataset_dir": str(source),
            "num_utts": len(samples),
            "audio_dir": str(audio_out),
            "format_counts": {fmt: sum(1 for x in samples.values() if x.get("format") == fmt)
                              for fmt in sorted({x.get("format", "wav") for x in samples.values()})},
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for env in envs.values():
            env.close()
        envs.clear()
        if data_out.exists():
            shutil.rmtree(data_out)
        if audio_out.exists():
            shutil.rmtree(audio_out)
        os.replace(tmp_data, data_out)
        os.replace(tmp_audio, audio_out)
    finally:
        for env in envs.values():
            env.close()
        if tmp_data.exists():
            shutil.rmtree(tmp_data, ignore_errors=True)
        if tmp_audio.exists():
            shutil.rmtree(tmp_audio, ignore_errors=True)
    print(f"exported {len(samples)} utterances to {data_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
