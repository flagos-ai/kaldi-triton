#!/usr/bin/env python3
"""Compute character error rate for every Kaldi scoring hypothesis candidate."""

from __future__ import annotations

import argparse
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--decode-dir", type=Path, required=True)
    return parser.parse_args()


def read_transcripts(path: Path) -> dict[str, list[str]]:
    transcripts: dict[str, list[str]] = {}
    for number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = raw_line.split(maxsplit=1)
        if not fields:
            continue
        utterance = fields[0]
        if utterance in transcripts:
            raise ValueError(f"duplicate utterance {utterance!r} in {path}:{number}")
        text = fields[1] if len(fields) == 2 else ""
        transcripts[utterance] = [char for char in text if not char.isspace()]
    return transcripts


def edit_counts(reference: list[str], hypothesis: list[str]) -> tuple[int, int, int]:
    # Cells are (errors, insertions, deletions, substitutions).  Tuple ordering
    # also makes tie-breaking deterministic across platforms.
    previous = [(index, index, 0, 0) for index in range(len(hypothesis) + 1)]
    for ref_index, ref_char in enumerate(reference, 1):
        current = [(ref_index, 0, ref_index, 0)]
        for hyp_index, hyp_char in enumerate(hypothesis, 1):
            if ref_char == hyp_char:
                current.append(previous[hyp_index - 1])
                continue
            deletion = previous[hyp_index]
            insertion = current[hyp_index - 1]
            substitution = previous[hyp_index - 1]
            current.append(
                min(
                    (deletion[0] + 1, deletion[1], deletion[2] + 1, deletion[3]),
                    (insertion[0] + 1, insertion[1] + 1, insertion[2], insertion[3]),
                    (substitution[0] + 1, substitution[1], substitution[2], substitution[3] + 1),
                )
            )
        previous = current
    _, insertions, deletions, substitutions = previous[-1]
    return insertions, deletions, substitutions


def score(reference: dict[str, list[str]], hypothesis: dict[str, list[str]]) -> tuple[int, int, int, int]:
    insertions = deletions = substitutions = 0
    reference_chars = sum(len(chars) for chars in reference.values())
    for utterance, ref_chars in reference.items():
        ins, dele, sub = edit_counts(ref_chars, hypothesis.get(utterance, []))
        insertions += ins
        deletions += dele
        substitutions += sub
    for utterance, hyp_chars in hypothesis.items():
        if utterance not in reference:
            insertions += len(hyp_chars)
    return insertions, deletions, substitutions, reference_chars


def main() -> int:
    args = parse_args()
    scoring_dir = args.decode_dir / "scoring_kaldi"
    reference_path = scoring_dir / "test_filt.txt"
    if not reference_path.is_file():
        reference_path = args.reference
    reference = read_transcripts(reference_path)
    candidates = sorted(scoring_dir.glob("penalty_*/*.txt"))
    if not reference or not candidates:
        raise SystemExit("non-empty reference and hypothesis candidates are required")

    best: tuple[float, str] | None = None
    valid_candidates = 0
    for candidate in candidates:
        hypothesis = read_transcripts(candidate)
        if not hypothesis:
            continue
        insertions, deletions, substitutions, reference_chars = score(reference, hypothesis)
        if reference_chars <= 0:
            raise SystemExit("reference contains zero scoreable characters")
        errors = insertions + deletions + substitutions
        cer = 100.0 * errors / reference_chars
        if not math.isfinite(cer):
            raise SystemExit("CER is not finite")
        penalty = candidate.parent.name.removeprefix("penalty_")
        lmwt = candidate.stem
        line = (
            f"%WER {cer:.2f} [ {errors} / {reference_chars}, "
            f"{insertions} ins, {deletions} del, {substitutions} sub ]"
        )
        (args.decode_dir / f"cer_{lmwt}_{penalty}").write_text(line + "\n", encoding="utf-8")
        valid_candidates += 1
        if best is None or cer < best[0]:
            best = (cer, line)

    if best is None or valid_candidates != len(candidates):
        raise SystemExit(
            f"all hypothesis candidates must be non-empty: valid={valid_candidates} total={len(candidates)}"
        )
    (scoring_dir / "best_cer").write_text(best[1] + "\n", encoding="utf-8")
    print(best[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
