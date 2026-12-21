"""LibriSpeech m13 Chain 1d adapter for external ASR data-dir validation."""

from __future__ import annotations

import json
import os
import re
import shutil
import shlex
from pathlib import Path

from core.command import run_command


MODEL_DIR = "exp/chain_cleaned/tdnn_1d_sp"
EXTRACTOR_DIR = "exp/nnet3_cleaned/extractor"
GRAPH_DIR = f"{MODEL_DIR}/graph_tgsmall"

DEFAULT_REQUIRED_PATHS = [
    "conf/decode.config",
    "conf/mfcc_hires.conf",
    "data/lang_test_tgsmall/words.txt",
    f"{EXTRACTOR_DIR}/final.ie",
    f"{MODEL_DIR}/final.mdl",
    f"{MODEL_DIR}/tree",
    f"{MODEL_DIR}/cmvn_opts",
    f"{MODEL_DIR}/configs",
    f"{MODEL_DIR}/frame_subsampling_factor",
    f"{GRAPH_DIR}/HCLG.fst",
    f"{GRAPH_DIR}/words.txt",
    f"{GRAPH_DIR}/phones/word_boundary.int",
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
    bundle_dir, missing = _resolve_bundle(model)
    if bundle_dir is None:
        return {
            "status": "blocked",
            "note": "LibriSpeech Chain bundle is missing required paths: " + ", ".join(missing),
            "model_bundle": str(model.get("bundle_dir", "")),
            "backend_results": [],
            "comparison": {},
        }

    workspace_root = artifact_dir / "workspace"
    recipe_dir = workspace_root / "egs" / "librispeech" / "s5"
    try:
        workspace_prepare = _prepare_workspace(
            recipe_dir=recipe_dir,
            workspace_root=workspace_root,
            kaldi_root=kaldi_root,
            bundle_dir=bundle_dir,
            data_dir=data_dir,
            dataset_name=dataset["name"],
            cmd_runner=cmd_runner,
            max_utts=max_utts,
            resume=resume,
        )
    except ValueError as exc:
        return {
            "status": "failed",
            "note": str(exc),
            "model_bundle": str(bundle_dir),
            "workspace": str(recipe_dir),
            "backend_results": [],
            "comparison": {},
        }

    runtime_env = _runtime_env(base_env, kaldi_root, bundle_dir)
    metric = dataset.get("score_metric", "wer")
    if resume:
        cached_backend_results = [
            _completed_decode_result(
                recipe_dir=recipe_dir,
                dataset_name=dataset["name"],
                backend=backend,
                metric=metric,
                artifact_dir=artifact_dir,
            )
            for backend in backends
        ]
        if all(item is not None for item in cached_backend_results):
            backend_results = [item for item in cached_backend_results if item is not None]
            comparison = _compare_backends(backend_results, metric)
            return {
                "status": "passed" if comparison.get("status") == "passed" else "failed",
                "note": "all requested backend decodes reused by --resume",
                "model_bundle": str(bundle_dir),
                "workspace": str(recipe_dir),
                "workspace_prepare": workspace_prepare,
                "preprocess": {
                    "status": "cached",
                    "returncode": 0,
                    "duration": 0.0,
                    "stdout": str(artifact_dir / "preprocess.stdout.log"),
                    "stderr": str(artifact_dir / "preprocess.stderr.log"),
                },
                "backend_results": backend_results,
                "comparison": comparison,
            }

    preprocess = _run_preprocess(
        recipe_dir=recipe_dir,
        dataset_name=dataset["name"],
        nj=nj,
        cmd_runner=cmd_runner,
        artifact_dir=artifact_dir,
        env=runtime_env,
        timeout=timeout,
    )
    if preprocess["returncode"] != 0:
        return {
            "status": "failed",
            "note": "LibriSpeech hires feature or iVector preparation failed",
            "model_bundle": str(bundle_dir),
            "workspace": str(recipe_dir),
            "workspace_prepare": workspace_prepare,
            "preprocess": preprocess,
            "backend_results": [],
            "comparison": {},
        }

    backend_results = []
    for backend in backends:
        backend_results.append(
            _run_decode(
                recipe_dir=recipe_dir,
                dataset_name=dataset["name"],
                backend=backend,
                nj=nj,
                cmd_runner=cmd_runner,
                artifact_dir=artifact_dir,
                env=runtime_env,
                timeout=timeout,
                resume=resume,
                metric=metric,
            )
        )

    comparison = _compare_backends(backend_results, metric)
    status = "passed" if comparison.get("status") == "passed" else "failed"
    return {
        "status": status,
        "note": comparison.get("note", ""),
        "model_bundle": str(bundle_dir),
        "workspace": str(recipe_dir),
        "workspace_prepare": workspace_prepare,
        "preprocess": preprocess,
        "backend_results": backend_results,
        "comparison": comparison,
    }


def _resolve_bundle(model: dict) -> tuple[Path | None, list[str]]:
    candidates = [model.get("bundle_dir"), *model.get("fallback_bundle_dirs", [])]
    required = list(model.get("required_paths") or DEFAULT_REQUIRED_PATHS)
    first_missing: list[str] = []
    for raw_candidate in candidates:
        if not raw_candidate:
            continue
        bundle_dir = Path(str(raw_candidate)).expanduser().resolve()
        missing = [rel for rel in required if not (bundle_dir / rel).exists()]
        if not missing:
            return bundle_dir, []
        if not first_missing:
            first_missing = [f"{bundle_dir}/{rel}" for rel in missing]
    return None, first_missing or required


def _prepare_workspace(
    *,
    recipe_dir: Path,
    workspace_root: Path,
    kaldi_root: Path,
    bundle_dir: Path,
    data_dir: Path,
    dataset_name: str,
    cmd_runner: str,
    max_utts: int | None,
    resume: bool,
) -> dict:
    state_path = workspace_root / ".asr-test-workspace.json"
    state = {
        "dataset": dataset_name,
        "kaldi_root": str(kaldi_root.resolve()),
        "bundle_dir": str(bundle_dir.resolve()),
        "data_dir": str(data_dir.resolve()),
        "cmd": cmd_runner,
        "max_utts": max_utts,
        "adapter": "librispeech_chain",
    }
    if resume and recipe_dir.is_dir():
        existing = _read_workspace_state(state_path)
        if existing is None:
            raise ValueError(f"cannot resume workspace without metadata: {state_path}")
        mismatches = _workspace_state_mismatches(existing, state)
        if mismatches:
            raise ValueError("resume workspace metadata does not match current request: " + ", ".join(mismatches))
        return {"status": "resumed", "state": str(state_path)}

    if workspace_root.exists():
        shutil.rmtree(workspace_root)
    recipe_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(kaldi_root / "egs" / "librispeech" / "s5", recipe_dir, symlinks=True, ignore=_recipe_ignore)

    _replace_with_symlink(recipe_dir / "steps", kaldi_root / "egs" / "wsj" / "s5" / "steps")
    _replace_with_symlink(recipe_dir / "utils", kaldi_root / "egs" / "wsj" / "s5" / "utils")
    triton_link = workspace_root / "egs" / "librispeech" / "triton"
    triton_link.parent.mkdir(parents=True, exist_ok=True)
    if triton_link.exists() or triton_link.is_symlink():
        triton_link.unlink()
    os.symlink(kaldi_root / "src" / "triton", triton_link)

    _write_path_sh(recipe_dir / "path.sh", kaldi_root)
    _write_cmd_sh(recipe_dir / "cmd.sh", cmd_runner)
    if cmd_runner == "local/run_gpu_balanced.pl":
        _install_local_runner(recipe_dir, kaldi_root)

    for rel in [
        "conf/decode.config",
        "conf/mfcc_hires.conf",
        "data/lang_test_tgsmall",
        EXTRACTOR_DIR,
        f"{MODEL_DIR}/final.mdl",
        f"{MODEL_DIR}/tree",
        f"{MODEL_DIR}/phones.txt",
        f"{MODEL_DIR}/cmvn_opts",
        f"{MODEL_DIR}/configs",
        f"{MODEL_DIR}/frame_subsampling_factor",
        GRAPH_DIR,
    ]:
        source = bundle_dir / rel
        if source.exists():
            _copy_path(source, recipe_dir / rel)

    target_data_dir = recipe_dir / "data" / dataset_name
    if target_data_dir.exists():
        shutil.rmtree(target_data_dir)
    shutil.copytree(data_dir, target_data_dir, symlinks=True)
    if max_utts is not None:
        _limit_data_dir(target_data_dir, max_utts)
    _write_workspace_state(state_path, state)
    return {"status": "created", "state": str(state_path)}


def _read_workspace_state(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_workspace_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _workspace_state_mismatches(existing: dict, expected: dict) -> list[str]:
    mismatches = []
    for key, value in expected.items():
        if existing.get(key) != value:
            mismatches.append(f"{key}: existing={existing.get(key)!r} requested={value!r}")
    return mismatches


def _recipe_ignore(_dir: str, names: list[str]) -> set[str]:
    ignored = {"data", "exp", "mfcc", "mfcc_hires", ".backup"}
    return {name for name in names if name in ignored}


def _replace_with_symlink(path: Path, target: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    os.symlink(target.resolve(), path)


def _copy_path(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)
    if source.is_dir():
        shutil.copytree(source, target, symlinks=True)
    else:
        shutil.copy2(source, target)


def _write_path_sh(path: Path, kaldi_root: Path) -> None:
    path.write_text(
        "\n".join(
            [
                f'export KALDI_ROOT="{kaldi_root}"',
                '[ -f "$KALDI_ROOT/tools/env.sh" ] && . "$KALDI_ROOT/tools/env.sh"',
                'export PATH="$PWD/utils/:$KALDI_ROOT/src/fstbin:$KALDI_ROOT/src/bin:$KALDI_ROOT/tools/openfst163/bin:$KALDI_ROOT/tools/openfst/bin:$PWD:$PATH"',
                '[ ! -f "$KALDI_ROOT/tools/config/common_path.sh" ] && echo >&2 "missing $KALDI_ROOT/tools/config/common_path.sh" && exit 1',
                '. "$KALDI_ROOT/tools/config/common_path.sh"',
                'export LC_ALL=C',
                'export PYTHONUNBUFFERED=1',
                '',
            ]
        ),
        encoding="utf-8",
    )


def _write_cmd_sh(path: Path, cmd_runner: str) -> None:
    path.write_text(
        "\n".join(
            [
                f"export train_cmd={cmd_runner}",
                f"export decode_cmd={cmd_runner}",
                f"export mkgraph_cmd={cmd_runner}",
                f"export cuda_cmd={cmd_runner}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _install_local_runner(recipe_dir: Path, kaldi_root: Path) -> None:
    local_dir = recipe_dir / "local"
    local_dir.mkdir(parents=True, exist_ok=True)
    runner = local_dir / "run_gpu_balanced.pl"
    source = kaldi_root / "egs" / "wsj" / "s5" / "utils" / "run.pl"
    text = source.read_text(encoding="utf-8")
    needle = '    print B "( " . $cmd . ") 2>>$logfile >> $logfile";'
    replacement = r'''    $cuda_prefix = "";
    if (defined $using_gpu && $using_gpu) {
      $gpu_count = $ENV{"KALDI_RUN_GPU_COUNT"};
      if (!(defined $gpu_count) || !($gpu_count > 0)) {
        $gpu_count = 0;
        if (open(P, "nvidia-smi -L |")) {
          $gpu_count++ while (<P>);
          close(P);
        }
      }
      if (!($gpu_count > 0)) { $gpu_count = 1; }
      $gpu_id = (defined $jobname ? (($jobid - $jobstart) % $gpu_count) : 0);
      $cuda_prefix = "CUDA_VISIBLE_DEVICES=$gpu_id ";
      open(F, ">>$logfile") || die "run_gpu_balanced.pl: Error opening log file $logfile (again)";
      print F "# GPU assignment: CUDA_VISIBLE_DEVICES=$gpu_id of $gpu_count visible GPUs\n";
      close(F);
    }
    print B "( " . $cuda_prefix . $cmd . ") 2>>$logfile >> $logfile";'''
    if needle not in text:
        raise RuntimeError(f"unable to install GPU-balanced runner; unexpected run.pl template: {source}")
    runner.write_text(text.replace(needle, replacement), encoding="utf-8")
    runner.chmod(0o755)


def _limit_data_dir(data_dir: Path, max_utts: int) -> None:
    if max_utts <= 0:
        raise ValueError("--max-utts must be positive")
    utt2spk = data_dir / "utt2spk"
    if not utt2spk.is_file():
        raise FileNotFoundError(f"missing utt2spk in {data_dir}")
    lines = [line for line in utt2spk.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected_lines = lines[:max_utts]
    selected_utts = {line.split(maxsplit=1)[0] for line in selected_lines}
    if len(selected_utts) == len(lines):
        return

    backup_dir = data_dir / ".asr-test-full-data"
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    backup_dir.mkdir(parents=True)
    for name in ["wav.scp", "text", "utt2spk", "spk2utt", "segments", "reco2file_and_channel"]:
        path = data_dir / name
        if path.exists():
            shutil.copy2(path, backup_dir / name)

    for name in ["wav.scp", "text", "segments", "reco2file_and_channel"]:
        path = data_dir / name
        if path.exists():
            _filter_utt_first_field(path, selected_utts)
    utt2spk.write_text("\n".join(selected_lines) + "\n", encoding="utf-8")
    _write_spk2utt(data_dir / "spk2utt", selected_lines)
    (data_dir / "subset.info").write_text(
        f"max_utts={max_utts}\nselected_utts={len(selected_utts)}\nsource_utt_count={len(lines)}\n",
        encoding="utf-8",
    )


def _filter_utt_first_field(path: Path, selected_utts: set[str]) -> None:
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        first = line.split(maxsplit=1)[0]
        if first in selected_utts:
            kept.append(line)
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")


def _write_spk2utt(path: Path, utt2spk_lines: list[str]) -> None:
    by_spk: dict[str, list[str]] = {}
    for line in utt2spk_lines:
        utt, spk = line.split(maxsplit=1)
        by_spk.setdefault(spk, []).append(utt)
    lines = [f"{spk} {' '.join(utts)}" for spk, utts in sorted(by_spk.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _runtime_env(base_env: dict[str, str], kaldi_root: Path, bundle_dir: Path) -> dict[str, str]:
    env = dict(base_env)
    env["KALDI_ROOT"] = str(kaldi_root)
    # Prefer an explicitly supplied decoder (useful on bare-metal validation
    # hosts where the resource bundle's container-only ffmpeg path is absent).
    flac_bin = env.get("KALDI_FLAC_BIN", "")
    if flac_bin:
        env["PATH"] = str(Path(flac_bin).expanduser().resolve().parent) + ":" + env.get("PATH", "")
    else:
        env["PATH"] = "/opt/kaldi-resources/flac-runtime/usr/bin:" + env.get("PATH", "")
    paths = [
        str(bundle_dir.parent.parent / "lib"),
        "/opt/kaldi-resources/flac-runtime/usr/lib/x86_64-linux-gnu",
        "/opt/kaldi-resources/lib",
        str(kaldi_root / "src" / "lib"),
        str(kaldi_root / "src" / "nnet3"),
        str(kaldi_root / "src" / "triton" / "generated" / "cudamatrix"),
        str(kaldi_root / "src" / "triton" / "generated" / "cudafeat"),
        str(kaldi_root / "src" / "triton" / "generated" / "cudadecoder"),
        str(kaldi_root / "src" / "triton" / "generated" / "chain"),
        str(kaldi_root / "tools" / "openblas" / "usr" / "lib"),
        str(kaldi_root / "tools" / "openblas" / "usr" / "lib" / "x86_64-linux-gnu" / "openblas-pthread"),
        str(kaldi_root / "tools" / "gfortran" / "usr" / "lib"),
        str(kaldi_root / "tools" / "gfortran" / "usr" / "lib" / "x86_64-linux-gnu"),
    ]
    if env.get("LD_LIBRARY_PATH"):
        paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(paths)
    return env


def _run_preprocess(
    *,
    recipe_dir: Path,
    dataset_name: str,
    nj: int,
    cmd_runner: str,
    artifact_dir: Path,
    env: dict[str, str],
    timeout: int | None,
) -> dict:
    q_dataset = shlex.quote(dataset_name)
    q_cmd = shlex.quote(cmd_runner)
    max_feature_nj = max(1, nj)
    max_ivector_nj = max(1, min(nj, 20))
    script = f"""
set -euo pipefail
. ./path.sh
rm -rf data/{q_dataset}_hires exp/make_mfcc/{q_dataset}_hires exp/nnet3_cleaned/ivectors_{q_dataset}_hires
utils/fix_data_dir.sh data/{q_dataset}
utils/copy_data_dir.sh --validate-opts '--non-print' data/{q_dataset} data/{q_dataset}_hires
feature_nj=$(wc -l < data/{q_dataset}_hires/spk2utt)
if [ "$feature_nj" -gt {max_feature_nj} ]; then feature_nj={max_feature_nj}; fi
if [ "$feature_nj" -lt 1 ]; then feature_nj=1; fi
steps/make_mfcc.sh --nj "$feature_nj" --mfcc-config conf/mfcc_hires.conf --cmd {q_cmd} data/{q_dataset}_hires
steps/compute_cmvn_stats.sh data/{q_dataset}_hires
utils/fix_data_dir.sh data/{q_dataset}_hires
ivector_nj=$(wc -l < data/{q_dataset}_hires/spk2utt)
if [ "$ivector_nj" -gt {max_ivector_nj} ]; then ivector_nj={max_ivector_nj}; fi
if [ "$ivector_nj" -lt 1 ]; then ivector_nj=1; fi
steps/online/nnet2/extract_ivectors_online.sh --cmd {q_cmd} --nj "$ivector_nj" data/{q_dataset}_hires exp/nnet3_cleaned/extractor exp/nnet3_cleaned/ivectors_{q_dataset}_hires
"""
    return run_command(
        ["bash", "-lc", script],
        cwd=recipe_dir,
        env=env,
        stdout_path=artifact_dir / "preprocess.stdout.log",
        stderr_path=artifact_dir / "preprocess.stderr.log",
        timeout=timeout,
    )


def _run_decode(
    *,
    recipe_dir: Path,
    dataset_name: str,
    backend: str,
    nj: int,
    cmd_runner: str,
    artifact_dir: Path,
    env: dict[str, str],
    timeout: int | None,
    resume: bool,
    metric: str,
) -> dict:
    q_dataset = shlex.quote(dataset_name)
    q_backend = shlex.quote(backend)
    q_cmd = shlex.quote(cmd_runner)
    decode_dir = f"{MODEL_DIR}/decode_{dataset_name}_{backend}_tgsmall"
    full_decode_dir = recipe_dir / decode_dir
    if resume:
        completed = _completed_decode_result(
            recipe_dir=recipe_dir,
            dataset_name=dataset_name,
            backend=backend,
            metric=metric,
            artifact_dir=artifact_dir,
        )
        if completed is not None:
            return completed

    decode_nj = max(1, min(nj, _line_count(recipe_dir / "data" / f"{dataset_name}_hires" / "spk2utt")))
    script = f"""
set -euo pipefail
. ./path.sh
export KALDI_KERNEL_BACKEND={q_backend}
rm -rf {shlex.quote(decode_dir)}
# L3 performance must exercise the accelerator path, rather than the
# default CPU ``nnet3-latgen-faster`` decoder.  ``--use-gpu true`` selects
# nnet3-latgen-faster-batch, which initializes the CUDA device and routes
# matrix operations through the requested KALDI_KERNEL_BACKEND (cuda or
# triton).  Keep graph-search threads bounded by the requested Kaldi job
# count so that the CUDA and Triton runs have the same execution shape.
steps/nnet3/decode.sh --acwt 1.0 --post-decode-acwt 10.0 --nj {decode_nj} --cmd {q_cmd} --use-gpu true --num-threads {max(1, min(20, nj))} --online-ivector-dir exp/nnet3_cleaned/ivectors_{q_dataset}_hires {GRAPH_DIR} data/{q_dataset}_hires {shlex.quote(decode_dir)}
"""
    result = run_command(
        ["bash", "-lc", script],
        cwd=recipe_dir,
        env=env,
        stdout_path=artifact_dir / f"decode-{backend}.stdout.log",
        stderr_path=artifact_dir / f"decode-{backend}.stderr.log",
        timeout=timeout,
    )
    best_wer = _best_score(full_decode_dir, "wer")
    best_cer = _best_score(full_decode_dir, "cer")
    return {
        "backend": backend,
        "status": "passed" if result["returncode"] == 0 else "failed",
        "duration": result["duration"],
        "returncode": result["returncode"],
        "stdout": result["stdout"],
        "stderr": result["stderr"],
        "decode_dir": str(full_decode_dir),
        "best_wer": best_wer,
        "best_cer": best_cer,
        "resume_reused": False,
        "note": "" if result["returncode"] == 0 else "decode command failed",
    }


def _completed_decode_result(
    *,
    recipe_dir: Path,
    dataset_name: str,
    backend: str,
    metric: str,
    artifact_dir: Path,
) -> dict | None:
    decode_dir = recipe_dir / MODEL_DIR / f"decode_{dataset_name}_{backend}_tgsmall"
    best_wer = _best_score(decode_dir, "wer")
    best_cer = _best_score(decode_dir, "cer")
    required_score = best_cer if metric == "cer" else best_wer
    if not required_score:
        return None
    timing_logs = sorted(decode_dir.glob("log/decode.*.log"))
    from core.decode_timing import has_complete_decode_timing
    if not has_complete_decode_timing(decode_dir, recipe_dir / "data" / f"{dataset_name}_hires"):
        return None
    stdout_path = artifact_dir / f"decode-{backend}.stdout.log"
    stderr_path = artifact_dir / f"decode-{backend}.stderr.log"
    return {
        "backend": backend,
        "status": "cached",
        "duration": 0.0,
        "returncode": 0,
        "stdout": str(stdout_path) if stdout_path.exists() else "",
        "stderr": str(stderr_path) if stderr_path.exists() else "",
        "decode_dir": str(decode_dir),
        "best_wer": best_wer,
        "best_cer": best_cer,
        "resume_reused": True,
        "note": "completed backend decode reused by --resume",
    }


def _best_score(decode_dir: Path, metric: str) -> str:
    best_file = decode_dir / "scoring_kaldi" / f"best_{metric}"
    if best_file.is_file() and best_file.stat().st_size > 0:
        return best_file.read_text(encoding="utf-8", errors="replace").strip()
    candidates = sorted(decode_dir.glob(f"{metric}_*"))
    best_line = ""
    best_value: float | None = None
    for candidate in candidates:
        for line in candidate.read_text(encoding="utf-8", errors="replace").splitlines():
            value = _extract_percent(line)
            if value is not None and (best_value is None or value < best_value):
                best_value = value
                best_line = line.strip()
    return best_line


def _compare_backends(backend_results: list[dict], metric: str) -> dict:
    passed = [item for item in backend_results if item.get("status") in {"passed", "cached"}]
    if len(passed) != len(backend_results):
        return {
            "status": "failed",
            "invariant": "backend-completion",
            "note": "one or more backend decodes failed",
        }
    by_backend = {item["backend"]: item for item in passed}
    if "cuda" not in by_backend or "triton" not in by_backend:
        return {
            "status": "passed",
            "invariant": "single-backend-completion",
            "note": "single backend run completed; no cuda/triton parity comparison requested",
        }
    score_key = "best_cer" if metric == "cer" else "best_wer"
    cuda_score = by_backend["cuda"].get(score_key, "")
    triton_score = by_backend["triton"].get(score_key, "")
    cuda_value = _extract_percent(cuda_score)
    triton_value = _extract_percent(triton_score)
    # Error rates are directional quality metrics.  Triton is accepted when
    # it is no worse than CUDA, or is at most 5% relatively worse than CUDA.
    # The latter is a relative tolerance (not percentage points):
    # triton <= cuda * 1.05.  Do not use an exact-match gate.
    if cuda_value is not None and triton_value is not None:
        delta = triton_value - cuda_value
        relative_delta = (delta / cuda_value) if cuda_value > 0 else (0.0 if triton_value <= 0 else float("inf"))
        if triton_value <= cuda_value or relative_delta <= 0.05:
            return {
                "status": "passed",
                "invariant": f"{metric}-triton-within-5pct",
                "note": f"cuda {metric}={cuda_value:.6g}; triton {metric}={triton_value:.6g}; delta={delta:+.6g}; relative_delta={relative_delta:+.6%}",
            }
        return {
            "status": "failed",
            "invariant": f"{metric}-triton-worse",
            "note": f"cuda {metric}={cuda_value:.6g}; triton {metric}={triton_value:.6g}; delta={delta:+.6g}; relative_delta={relative_delta:+.6%}",
        }
    return {
        "status": "failed",
        "invariant": f"{metric}-unparseable",
        "note": f"cuda {metric}={cuda_score}; triton {metric}={triton_score}",
    }


def _extract_percent(text: str) -> float | None:
    match = re.search(r"%WER\s+([0-9.]+)", str(text))
    if not match:
        return None
    return float(match.group(1))


def _line_count(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
