#!/usr/bin/env python3
"""Offline normalized scoring for FLEURS English and Arabic ASR-test runs."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path


SPECIAL_SYMBOLS = {"<eps>", "<UNK>", "!SIL", "<SPOKEN_NOISE>"}
WER_RE = re.compile(r"%WER\s+([0-9.]+)\s+\[\s+(\d+)\s+/\s+(\d+),\s+(\d+)\s+ins,\s+(\d+)\s+del,\s+(\d+)\s+sub")
EN_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:[,.]\d+)*(?:st|nd|rd|th)?", re.IGNORECASE)

ARABIC_DIACRITICS = {
    "\u0610", "\u0611", "\u0612", "\u0613", "\u0614", "\u0615", "\u0616", "\u0617",
    "\u0618", "\u0619", "\u061a", "\u064b", "\u064c", "\u064d", "\u064e", "\u064f",
    "\u0650", "\u0651", "\u0652", "\u0653", "\u0654", "\u0655", "\u0656", "\u0657",
    "\u0658", "\u0659", "\u065a", "\u065b", "\u065c", "\u065d", "\u065e", "\u065f",
    "\u0670", "\u06d6", "\u06d7", "\u06d8", "\u06d9", "\u06da", "\u06db", "\u06dc",
    "\u06df", "\u06e0", "\u06e1", "\u06e2", "\u06e3", "\u06e4", "\u06e7", "\u06e8",
    "\u06ea", "\u06eb", "\u06ec", "\u06ed",
}

BUCKWALTER = {
    "\u0621": "'",
    "\u0622": "|",
    "\u0623": ">",
    "\u0624": "&",
    "\u0625": "<",
    "\u0626": "}",
    "\u0627": "A",
    "\u0628": "b",
    "\u0629": "p",
    "\u062a": "t",
    "\u062b": "v",
    "\u062c": "j",
    "\u062d": "H",
    "\u062e": "x",
    "\u062f": "d",
    "\u0630": "*",
    "\u0631": "r",
    "\u0632": "z",
    "\u0633": "s",
    "\u0634": "$",
    "\u0635": "S",
    "\u0636": "D",
    "\u0637": "T",
    "\u0638": "Z",
    "\u0639": "E",
    "\u063a": "g",
    "\u0640": "",
    "\u0641": "f",
    "\u0642": "q",
    "\u0643": "k",
    "\u0644": "l",
    "\u0645": "m",
    "\u0646": "n",
    "\u0647": "h",
    "\u0648": "w",
    "\u0649": "Y",
    "\u064a": "y",
    "\u0671": "{",
    "\u067e": "P",
    "\u0686": "J",
    "\u0698": "R",
    "\u06a4": "V",
    "\u06a9": "k",
    "\u06af": "G",
    "\u06c0": "&",
    "\u06c1": "h",
    "\u06cc": "y",
    "\u06d2": "Y",
}

ONES = {
    0: "ZERO",
    1: "ONE",
    2: "TWO",
    3: "THREE",
    4: "FOUR",
    5: "FIVE",
    6: "SIX",
    7: "SEVEN",
    8: "EIGHT",
    9: "NINE",
    10: "TEN",
    11: "ELEVEN",
    12: "TWELVE",
    13: "THIRTEEN",
    14: "FOURTEEN",
    15: "FIFTEEN",
    16: "SIXTEEN",
    17: "SEVENTEEN",
    18: "EIGHTEEN",
    19: "NINETEEN",
}
TENS = {
    20: "TWENTY",
    30: "THIRTY",
    40: "FORTY",
    50: "FIFTY",
    60: "SIXTY",
    70: "SEVENTY",
    80: "EIGHTY",
    90: "NINETY",
}
ORDINAL_ONES = {
    0: "ZEROTH",
    1: "FIRST",
    2: "SECOND",
    3: "THIRD",
    4: "FOURTH",
    5: "FIFTH",
    6: "SIXTH",
    7: "SEVENTH",
    8: "EIGHTH",
    9: "NINTH",
    10: "TENTH",
    11: "ELEVENTH",
    12: "TWELFTH",
    13: "THIRTEENTH",
    14: "FOURTEENTH",
    15: "FIFTEENTH",
    16: "SIXTEENTH",
    17: "SEVENTEENTH",
    18: "EIGHTEENTH",
    19: "NINETEENTH",
}
ORDINAL_TENS = {
    20: "TWENTIETH",
    30: "THIRTIETH",
    40: "FORTIETH",
    50: "FIFTIETH",
    60: "SIXTIETH",
    70: "SEVENTIETH",
    80: "EIGHTIETH",
    90: "NINETIETH",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Re-score existing FLEURS ASR-test decode outputs with normalized text contracts."
    )
    parser.add_argument("--language", choices=["en", "ar"], required=True)
    parser.add_argument("--run-dir", type=Path, help="ASR-test run directory used to infer reference, words, and decode dirs.")
    parser.add_argument("--reference", type=Path, help="Kaldi text file. Overrides --run-dir inference.")
    parser.add_argument("--words", type=Path, help="Kaldi words.txt. Overrides --run-dir inference.")
    parser.add_argument(
        "--decode",
        action="append",
        default=[],
        metavar="BACKEND=DIR",
        help="Decode dir to score. Can be repeated. Overrides --run-dir inference.",
    )
    parser.add_argument("--output-dir", type=Path, help="Directory for summary.json/report.md and normalized text.")
    parser.add_argument("--sample-limit", type=int, default=25, help="Number of OOV samples to keep in reports.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = resolve_config(args)
    config["output_dir"].mkdir(parents=True, exist_ok=True)

    references = read_kaldi_text(config["reference"])
    word_to_id, id_to_word = read_words(config["words"])
    vocab = {word for word in word_to_id if not is_special(word)}

    stage_refs = build_reference_stages(args.language, references)
    normalized_refs = stage_refs["normalized"]
    oov_stats = {
        stage: compute_oov_stats(tokens_by_utt, vocab, args.sample_limit)
        for stage, tokens_by_utt in stage_refs.items()
    }

    backend_results = []
    for backend, decode_dir in sorted(config["decode_dirs"].items()):
        candidate_results = score_decode_dir(
            language=args.language,
            backend=backend,
            decode_dir=decode_dir,
            normalized_refs=normalized_refs,
            id_to_word=id_to_word,
        )
        backend_results.append(candidate_results)

    comparison = compare_backend_results(backend_results)
    summary = {
        "language": args.language,
        "contract": contract_description(args.language),
        "reference": str(config["reference"]),
        "words": str(config["words"]),
        "output_dir": str(config["output_dir"]),
        "oov_stats": oov_stats,
        "backend_results": backend_results,
        "comparison": comparison,
    }

    write_normalized_text(config["output_dir"] / "ref.normalized.txt", normalized_refs)
    for result in backend_results:
        best = result.get("best_normalized_wer")
        if best:
            write_normalized_text(config["output_dir"] / f"hyp.{result['backend']}.best.txt", best["hypotheses"])
            best.pop("hypotheses", None)

    (config["output_dir"] / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (config["output_dir"] / "report.md").write_text(render_markdown(summary), encoding="utf-8")
    print(f"wrote normalized scoring report: {config['output_dir'] / 'report.md'}")
    return 0 if comparison.get("status") == "passed" else 1


def resolve_config(args: argparse.Namespace) -> dict:
    inferred = infer_from_run_dir(args.language, args.run_dir) if args.run_dir else {}
    reference = args.reference or inferred.get("reference")
    words = args.words or inferred.get("words")
    decode_dirs = parse_decode_args(args.decode) if args.decode else inferred.get("decode_dirs", {})
    output_dir = args.output_dir or inferred.get("output_dir")
    missing = []
    if not reference:
        missing.append("--reference or --run-dir")
    if not words:
        missing.append("--words or --run-dir")
    if not decode_dirs:
        missing.append("--decode or --run-dir")
    if not output_dir:
        missing.append("--output-dir or --run-dir")
    if missing:
        raise SystemExit("missing required path input: " + ", ".join(missing))
    for path_name, path in [("reference", reference), ("words", words)]:
        if not Path(path).is_file():
            raise SystemExit(f"{path_name} does not exist: {path}")
    for backend, decode_dir in decode_dirs.items():
        if not Path(decode_dir).is_dir():
            raise SystemExit(f"decode dir for {backend} does not exist: {decode_dir}")
    return {
        "reference": Path(reference),
        "words": Path(words),
        "decode_dirs": {backend: Path(path) for backend, path in decode_dirs.items()},
        "output_dir": Path(output_dir),
    }


def infer_from_run_dir(language: str, run_dir: Path | None) -> dict:
    if run_dir is None:
        return {}
    run_dir = run_dir.resolve()
    if language == "en":
        workspace = run_dir / "artifacts" / "fleurs-en" / "workspace" / "egs" / "librispeech" / "s5"
        model_dir = workspace / "exp" / "chain_cleaned" / "tdnn_1d_sp"
        return {
            "reference": workspace / "data" / "fleurs-en_hires" / "text",
            "words": model_dir / "graph_tgsmall" / "words.txt",
            "decode_dirs": {
                "cuda": model_dir / "decode_fleurs-en_cuda_tgsmall",
                "triton": model_dir / "decode_fleurs-en_triton_tgsmall",
            },
            "output_dir": run_dir / "normalized-scoring",
        }
    workspace = run_dir / "artifacts" / "fleurs-ar" / "workspace" / "egs" / "mgb2_arabic" / "s5"
    model_dir = workspace / "exp" / "chain_mer80" / "tdnn_lstm_1a_sp_bi"
    return {
        "reference": workspace / "data" / "fleurs-ar_hires" / "text",
        "words": workspace / "exp" / "chain_mer80" / "graph" / "words.txt",
        "decode_dirs": {
            "cuda": model_dir / "decode_fleurs-ar_cuda_mgb2",
            "triton": model_dir / "decode_fleurs-ar_triton_mgb2",
        },
        "output_dir": run_dir / "normalized-scoring",
    }


def parse_decode_args(raw_items: list[str]) -> dict[str, Path]:
    parsed = {}
    for item in raw_items:
        if "=" not in item:
            raise SystemExit(f"--decode must be BACKEND=DIR: {item}")
        backend, path = item.split("=", 1)
        backend = backend.strip()
        if not backend:
            raise SystemExit(f"empty backend in --decode {item}")
        parsed[backend] = Path(path)
    return parsed


def read_kaldi_text(path: Path) -> dict[str, list[str]]:
    data = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        data[parts[0]] = parts[1:]
    return data


def read_words(path: Path) -> tuple[dict[str, int], dict[int, str]]:
    word_to_id = {}
    id_to_word = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        word, raw_id = line.rsplit(maxsplit=1)
        try:
            word_id = int(raw_id)
        except ValueError:
            continue
        word_to_id[word] = word_id
        id_to_word[word_id] = word
    return word_to_id, id_to_word


def build_reference_stages(language: str, references: dict[str, list[str]]) -> dict[str, dict[str, list[str]]]:
    if language == "en":
        return {
            "raw_exact": references,
            "uppercase_punct_split": {
                utt: normalize_english_text(" ".join(tokens), verbalize_numbers=False)
                for utt, tokens in references.items()
            },
            "normalized": {
                utt: normalize_english_text(" ".join(tokens), verbalize_numbers=True)
                for utt, tokens in references.items()
            },
        }
    return {
        "raw_unicode": references,
        "simple_no_punct": {
            utt: normalize_arabic_simple(" ".join(tokens))
            for utt, tokens in references.items()
        },
        "normalized": {
            utt: normalize_arabic_buckwalter(" ".join(tokens))
            for utt, tokens in references.items()
        },
    }


def normalize_english_text(text: str, *, verbalize_numbers: bool) -> list[str]:
    text = text.replace("\u2018", "'").replace("\u2019", "'").replace("\u02bc", "'")
    text = text.replace("\u201c", " ").replace("\u201d", " ").replace("&", " AND ")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    tokens = []
    for match in EN_TOKEN_RE.finditer(text):
        token = match.group(0).upper().strip("'")
        if not token:
            continue
        if any(ch.isdigit() for ch in token):
            tokens.extend(verbalize_number_token(token) if verbalize_numbers else [token])
        else:
            tokens.append(token)
    return tokens


def verbalize_number_token(token: str) -> list[str]:
    token = token.replace(",", "")
    ordinal_match = re.fullmatch(r"(\d+)(ST|ND|RD|TH)", token)
    if ordinal_match:
        return number_to_ordinal_words(int(ordinal_match.group(1)))
    if "." in token:
        integer, fractional = token.split(".", 1)
        words = number_to_words(int(integer)) if integer else ["ZERO"]
        words.append("POINT")
        for digit in fractional:
            if digit.isdigit():
                words.extend(number_to_words(int(digit)))
        return words
    if token.isdigit():
        value = int(token)
        if value <= 999_999_999:
            return number_to_words(value)
        return [ONES[int(ch)] for ch in token]
    return [token]


def number_to_words(value: int) -> list[str]:
    if value < 20:
        return [ONES[value]]
    if value < 100:
        tens = value // 10 * 10
        rest = value % 10
        return [TENS[tens]] + ([] if rest == 0 else [ONES[rest]])
    if value < 1000:
        rest = value % 100
        words = [ONES[value // 100], "HUNDRED"]
        return words if rest == 0 else words + number_to_words(rest)
    for scale, name in [(1_000_000, "MILLION"), (1000, "THOUSAND")]:
        if value >= scale:
            rest = value % scale
            words = number_to_words(value // scale) + [name]
            return words if rest == 0 else words + number_to_words(rest)
    raise ValueError(f"unsupported number: {value}")


def number_to_ordinal_words(value: int) -> list[str]:
    if value < 20:
        return [ORDINAL_ONES[value]]
    if value < 100:
        tens = value // 10 * 10
        rest = value % 10
        return [ORDINAL_TENS[tens]] if rest == 0 else [TENS[tens], ORDINAL_ONES[rest]]
    cardinal = number_to_words(value)
    if cardinal[-1] == "HUNDRED":
        cardinal[-1] = "HUNDREDTH"
    elif cardinal[-1] == "THOUSAND":
        cardinal[-1] = "THOUSANDTH"
    elif cardinal[-1] == "MILLION":
        cardinal[-1] = "MILLIONTH"
    else:
        last_value = next((num for num, word in ONES.items() if word == cardinal[-1]), None)
        if last_value is not None:
            cardinal[-1] = ORDINAL_ONES[last_value]
        else:
            tens_value = next((num for num, word in TENS.items() if word == cardinal[-1]), None)
            if tens_value is not None:
                cardinal[-1] = ORDINAL_TENS[tens_value]
    return cardinal


def normalize_arabic_simple(text: str) -> list[str]:
    chars = []
    for ch in unicodedata.normalize("NFKC", text):
        if ch in ARABIC_DIACRITICS or ch == "\u0640":
            continue
        if ch.isspace() or unicodedata.category(ch)[0] in {"P", "S"}:
            chars.append(" ")
        else:
            chars.append(ch)
    return " ".join("".join(chars).split()).split()


def normalize_arabic_buckwalter(text: str) -> list[str]:
    tokens = []
    for token in normalize_arabic_simple(text):
        converted = []
        for ch in token:
            if ch in BUCKWALTER:
                converted.append(BUCKWALTER[ch])
            elif ch.isascii() and ch.isalnum():
                converted.append(ch)
        word = "".join(converted)
        if word:
            tokens.append(word)
    return tokens


def score_decode_dir(
    *,
    language: str,
    backend: str,
    decode_dir: Path,
    normalized_refs: dict[str, list[str]],
    id_to_word: dict[int, str],
) -> dict:
    if language == "en":
        candidates = load_english_candidates(decode_dir, id_to_word)
    else:
        candidates = load_arabic_candidates(decode_dir)
    scored = []
    for candidate, hypotheses in sorted(candidates.items()):
        score = score_hypotheses(normalized_refs, hypotheses)
        scored.append({"candidate": candidate, **score, "hypotheses": hypotheses})
    best = min(scored, key=lambda item: (item["wer"], item["errors"], item["candidate"])) if scored else None
    return {
        "backend": backend,
        "decode_dir": str(decode_dir),
        "raw_best_wer": raw_best_wer(decode_dir),
        "candidate_count": len(scored),
        "best_normalized_wer": best,
    }


def load_english_candidates(decode_dir: Path, id_to_word: dict[int, str]) -> dict[str, dict[str, list[str]]]:
    candidates = {}
    scoring_dir = decode_dir / "scoring"
    for path in sorted(scoring_dir.glob("*.tra")):
        hypotheses = {}
        for utt, raw_tokens in read_kaldi_text(path).items():
            words = []
            for token in raw_tokens:
                word = id_to_word.get(int(token), token) if token.isdigit() else token
                if not is_special(word):
                    words.append(word)
            hypotheses[utt] = words
        candidates[path.stem] = hypotheses
    return candidates


def load_arabic_candidates(decode_dir: Path) -> dict[str, dict[str, list[str]]]:
    candidates = {}
    scoring_dir = decode_dir / "scoring_kaldi" / "penalty_0.0"
    for path in sorted(scoring_dir.glob("*.txt")):
        hypotheses = {}
        for utt, raw_tokens in read_kaldi_text(path).items():
            hypotheses[utt] = [token for token in raw_tokens if not is_special(token)]
        candidates[f"{path.stem}.0.0"] = hypotheses
    return candidates


def score_hypotheses(refs: dict[str, list[str]], hyps: dict[str, list[str]]) -> dict:
    ins = dels = subs = errors = ref_words = scored_utts = missing_utts = 0
    for utt, ref_tokens in refs.items():
        hyp_tokens = hyps.get(utt)
        if hyp_tokens is None:
            missing_utts += 1
            continue
        utt_ins, utt_dels, utt_subs = edit_counts(ref_tokens, hyp_tokens)
        ins += utt_ins
        dels += utt_dels
        subs += utt_subs
        errors += utt_ins + utt_dels + utt_subs
        ref_words += len(ref_tokens)
        scored_utts += 1
    wer = 100.0 * errors / ref_words if ref_words else 0.0
    return {
        "wer": round(wer, 2),
        "wer_line": f"%WER {wer:.2f} [ {errors} / {ref_words}, {ins} ins, {dels} del, {subs} sub ]",
        "errors": errors,
        "ref_words": ref_words,
        "ins": ins,
        "del": dels,
        "sub": subs,
        "scored_utts": scored_utts,
        "missing_utts": missing_utts,
    }


def edit_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    rows = len(ref) + 1
    cols = len(hyp) + 1
    dp = [[(0, 0, 0, 0) for _ in range(cols)] for _ in range(rows)]
    for i in range(1, rows):
        prev = dp[i - 1][0]
        dp[i][0] = (prev[0] + 1, prev[1], prev[2] + 1, prev[3])
    for j in range(1, cols):
        prev = dp[0][j - 1]
        dp[0][j] = (prev[0] + 1, prev[1] + 1, prev[2], prev[3])
    for i in range(1, rows):
        for j in range(1, cols):
            choices = []
            if ref[i - 1] == hyp[j - 1]:
                choices.append(dp[i - 1][j - 1])
            else:
                prev = dp[i - 1][j - 1]
                choices.append((prev[0] + 1, prev[1], prev[2], prev[3] + 1))
            prev = dp[i - 1][j]
            choices.append((prev[0] + 1, prev[1], prev[2] + 1, prev[3]))
            prev = dp[i][j - 1]
            choices.append((prev[0] + 1, prev[1] + 1, prev[2], prev[3]))
            dp[i][j] = min(choices, key=lambda item: (item[0], item[3], item[2], item[1]))
    _, ins, dels, subs = dp[-1][-1]
    return ins, dels, subs


def compute_oov_stats(tokens_by_utt: dict[str, list[str]], vocab: set[str], sample_limit: int) -> dict:
    counter = Counter(token for tokens in tokens_by_utt.values() for token in tokens if token not in vocab)
    total = sum(len(tokens) for tokens in tokens_by_utt.values())
    oov = sum(counter.values())
    samples = [{"token": token, "count": count} for token, count in counter.most_common(sample_limit)]
    return {
        "tokens": total,
        "oov": oov,
        "oov_rate_percent": round(100.0 * oov / total, 2) if total else 0.0,
        "unique_oov": len(counter),
        "samples": samples,
    }


def compare_backend_results(results: list[dict]) -> dict:
    by_backend = {result["backend"]: result for result in results}
    if "cuda" not in by_backend or "triton" not in by_backend:
        return {"status": "passed", "invariant": "single-backend-normalized-scoring"}
    cuda = by_backend["cuda"].get("best_normalized_wer")
    triton = by_backend["triton"].get("best_normalized_wer")
    if not cuda or not triton:
        return {"status": "failed", "invariant": "normalized-score-present"}
    delta = triton["wer"] - cuda["wer"]
    relative_delta = (delta / cuda["wer"]) if cuda["wer"] > 0 else (0.0 if triton["wer"] <= 0 else float("inf"))
    if triton["wer"] <= cuda["wer"] or relative_delta <= 0.05:
        return {
            "status": "passed",
            "invariant": "normalized-wer-triton-within-5pct",
            "note": f"cuda wer={cuda['wer']:.6g}; triton wer={triton['wer']:.6g}; delta={delta:+.6g}; relative_delta={relative_delta:+.6%}",
        }
    return {
        "status": "failed",
        "invariant": "normalized-wer-triton-worse",
        "note": f"cuda wer={cuda['wer']:.6g}; triton wer={triton['wer']:.6g}; delta={delta:+.6g}; relative_delta={relative_delta:+.6%}",
    }


def raw_best_wer(decode_dir: Path) -> str:
    best_file = decode_dir / "scoring_kaldi" / "best_wer"
    if best_file.is_file():
        return best_file.read_text(encoding="utf-8", errors="replace").strip()
    best_line = ""
    best_value = None
    for path in sorted(decode_dir.glob("wer_*")):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        wer_lines = [line.strip() for line in lines if line.strip().startswith("%WER")]
        if not wer_lines:
            continue
        line = wer_lines[0]
        match = WER_RE.search(line)
        if not match:
            continue
        value = float(match.group(1))
        if best_value is None or value < best_value:
            best_value = value
            best_line = line
    return best_line


def write_normalized_text(path: Path, items: dict[str, list[str]]) -> None:
    path.write_text(
        "".join(f"{utt} {' '.join(tokens)}\n" for utt, tokens in sorted(items.items())),
        encoding="utf-8",
    )


def render_markdown(summary: dict) -> str:
    lines = [
        "# FLEURS Normalized Scoring Report",
        "",
        f"- Language: `{summary['language']}`",
        f"- Reference: `{summary['reference']}`",
        f"- Words: `{summary['words']}`",
        f"- Output Dir: `{summary['output_dir']}`",
        "",
        "## Contract",
        "",
    ]
    for item in summary["contract"]:
        lines.append(f"- {item}")
    lines.extend(["", "## OOV", "", "| Stage | Tokens | OOV | OOV Rate | Unique OOV | Top Samples |", "|---|---:|---:|---:|---:|---|"])
    for stage, stats in summary["oov_stats"].items():
        samples = ", ".join(f"{item['token']}:{item['count']}" for item in stats["samples"][:8])
        lines.append(
            f"| `{stage}` | {stats['tokens']} | {stats['oov']} | {stats['oov_rate_percent']:.2f}% | "
            f"{stats['unique_oov']} | {escape_md(samples)} |"
        )
    lines.extend(["", "## Backend Scores", "", "| Backend | Raw Best WER | Normalized Best WER | Candidate | Scored Utts | Missing Utts |", "|---|---|---|---|---:|---:|"])
    for result in summary["backend_results"]:
        best = result.get("best_normalized_wer") or {}
        lines.append(
            f"| `{result['backend']}` | {escape_md(result.get('raw_best_wer', ''))} | "
            f"{escape_md(best.get('wer_line', ''))} | `{best.get('candidate', '-')}` | "
            f"{best.get('scored_utts', '-')} | {best.get('missing_utts', '-')} |"
        )
    comparison = summary["comparison"]
    lines.extend(
        [
            "",
            "## Comparison",
            "",
            f"- Status: `{comparison.get('status', '-')}`",
            f"- Invariant: `{comparison.get('invariant', '-')}`",
            f"- Note: {escape_md(comparison.get('note', ''))}",
            "",
        ]
    )
    return "\n".join(lines)


def contract_description(language: str) -> list[str]:
    if language == "en":
        return [
            "Normalize FLEURS-en reference text with Unicode NFKD, ASCII accent stripping, uppercase tokens, punctuation removal, hyphen/slash splitting, apostrophe preservation, and deterministic number verbalization.",
            "Keep normalized reference OOV tokens in WER scoring and report their OOV rate against LibriSpeech graph_tgsmall/words.txt.",
            "Convert existing decode .tra word ids through words.txt, remove Kaldi special symbols, and re-score without rerunning full decode.",
        ]
    return [
        "Normalize FLEURS-ar reference text by removing Arabic diacritics, tatweel, and punctuation, then transliterating Arabic Unicode to Buckwalter symbols used by the MGB2 M9 graph.",
        "Keep normalized reference OOV tokens in WER scoring and report their OOV rate against MGB2 exp/chain_mer80/graph/words.txt.",
        "Use existing scoring_kaldi/penalty_0.0 hypothesis text and re-score without rerunning full decode.",
    ]


def is_special(word: str) -> bool:
    return word in SPECIAL_SYMBOLS or word.startswith("#") or (word.startswith("<") and word.endswith(">"))


def escape_md(value: str) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("|", "\\|")
        .replace("\n", " ")
    )


if __name__ == "__main__":
    raise SystemExit(main())
