#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: build-vosk-multilingual-bundle.sh [--force]

Downloads Vosk-compatible multilingual smoke models into:
  /opt/kaldi-resources/asr-test-resources/models/vosk

Archives are cached under:
  /opt/kaldi-resources/asr-test-resources/downloads/vosk

Thai is recorded as blocked_license_unconfirmed until its external candidate
license/source contract is explicitly confirmed.
USAGE
}

force=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --force)
      force=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

MODEL_ROOT="/opt/kaldi-resources/asr-test-resources/models/vosk"
DOWNLOAD_ROOT="/opt/kaldi-resources/asr-test-resources/downloads/vosk"
MANIFEST_PATH="$MODEL_ROOT/manifest.json"
TMP_ROWS="$(mktemp)"
trap 'rm -f "$TMP_ROWS"' EXIT

mkdir -p "$MODEL_ROOT" "$DOWNLOAD_ROOT"

MODELS=(
  "fleurs-de|vosk-model-small-de-0.15|https://alphacephei.com/vosk/models/vosk-model-small-de-0.15.zip|Apache 2.0|Vosk official model page"
  "fleurs-es|vosk-model-small-es-0.42|https://alphacephei.com/vosk/models/vosk-model-small-es-0.42.zip|Apache 2.0|Vosk official model page"
  "fleurs-fr|vosk-model-small-fr-0.22|https://alphacephei.com/vosk/models/vosk-model-small-fr-0.22.zip|Apache 2.0|Vosk official model page"
  "fleurs-hi|vosk-model-small-hi-0.22|https://alphacephei.com/vosk/models/vosk-model-small-hi-0.22.zip|Apache 2.0|Vosk official model page"
  "fleurs-it|vosk-model-small-it-0.22|https://alphacephei.com/vosk/models/vosk-model-small-it-0.22.zip|Apache 2.0|Vosk official model page"
  "fleurs-ja|vosk-model-small-ja-0.22|https://alphacephei.com/vosk/models/vosk-model-small-ja-0.22.zip|Apache 2.0|Vosk official model page"
  "fleurs-ko|vosk-model-small-ko-0.22|https://alphacephei.com/vosk/models/vosk-model-small-ko-0.22.zip|Apache 2.0|Vosk official model page"
  "fleurs-pt|vosk-model-small-pt-0.3|https://alphacephei.com/vosk/models/vosk-model-small-pt-0.3.zip|Apache 2.0|Vosk official model page"
  "fleurs-ru|vosk-model-small-ru-0.22|https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip|Apache 2.0|Vosk official model page"
  "fleurs-vi|vosk-model-small-vn-0.4|https://alphacephei.com/vosk/models/vosk-model-small-vn-0.4.zip|Apache 2.0|Vosk official model page"
)

for item in "${MODELS[@]}"; do
  IFS='|' read -r dataset model_name url license source <<<"$item"
  archive="$DOWNLOAD_ROOT/${model_name}.zip"
  lang="${dataset#fleurs-}"
  target_parent="$MODEL_ROOT/$lang"
  model_dir="$target_parent/$model_name"

  if [[ -s "$archive" ]] && ! unzip -tq "$archive" >/dev/null 2>&1; then
    echo "Removing invalid cached archive: $archive" >&2
    rm -f "$archive"
  fi

  if [[ "$force" -eq 1 || ! -s "$archive" ]]; then
    rm -f "$archive"
    part_archive="${archive}.part"
    rm -f "$part_archive"
    echo "Downloading $dataset: $url"
    curl -fL --retry 3 --retry-all-errors -o "$part_archive" "$url"
    unzip -tq "$part_archive" >/dev/null
    mv "$part_archive" "$archive"
  else
    echo "Reusing archive for $dataset: $archive"
  fi

  sha256="$(sha256sum "$archive" | awk '{print $1}')"
  if [[ "$force" -eq 1 || ! -d "$model_dir" ]]; then
    rm -rf "$target_parent"
    mkdir -p "$target_parent"
    unzip -q "$archive" -d "$target_parent"
  fi

  status="ready"
  if [[ ! -e "$model_dir/am/final.mdl" && ! -e "$model_dir/final.mdl" ]]; then
    status="blocked_contract_missing_paths"
  fi
  if [[ ! -e "$model_dir/conf/mfcc.conf" && ! -e "$model_dir/mfcc.conf" ]]; then
    status="blocked_contract_missing_paths"
  fi
  if [[ ! -e "$model_dir/graph/HCLr.fst" && ! -e "$model_dir/HCLr.fst" ]]; then
    status="blocked_contract_missing_paths"
  fi
  if [[ ! -e "$model_dir/graph/Gr.fst" && ! -e "$model_dir/Gr.fst" ]]; then
    status="blocked_contract_missing_paths"
  fi

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$dataset" "$model_name" "$url" "$archive" "$sha256" "$license" "$source" "$model_dir" "$status" >>"$TMP_ROWS"
done

printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
  "fleurs-th" \
  "commonvoice-th-vosk-v1-candidate" \
  "https://github.com/vistec-AI/commonvoice-th/releases/download/vosk-v1/model.zip" \
  "" \
  "" \
  "unconfirmed" \
  "https://github.com/vistec-AI/commonvoice-th" \
  "" \
  "blocked_license_unconfirmed" >>"$TMP_ROWS"

python3 - "$TMP_ROWS" "$MANIFEST_PATH" <<'PY'
import json
import sys
from pathlib import Path

rows_path = Path(sys.argv[1])
manifest_path = Path(sys.argv[2])
models = []
for line in rows_path.read_text(encoding="utf-8").splitlines():
    dataset, model_name, url, archive, sha256, license_name, source, model_dir, status = line.split("\t")
    models.append(
        {
            "dataset": dataset,
            "model_name": model_name,
            "download_url": url,
            "archive_path": archive,
            "sha256": sha256,
            "license": license_name,
            "source": source,
            "model_dir": model_dir,
            "status": status,
        }
    )

manifest = {
    "schema_version": 1,
    "description": "Vosk multilingual smoke models for ASR-test; smoke coverage only, not migrated Kaldi backend validation.",
    "model_root": str(manifest_path.parent),
    "models": models,
}
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY

python3 -m json.tool "$MANIFEST_PATH" >/dev/null
echo "Wrote $MANIFEST_PATH"
