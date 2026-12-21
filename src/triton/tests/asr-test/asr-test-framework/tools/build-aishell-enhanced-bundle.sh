#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: build-aishell-enhanced-bundle.sh [options]

Create an AISHELL s5 TDNN ASR bundle that can process new Kaldi data-dir
inputs. The script starts from a validated baseline bundle and adds the
preprocessing artifacts required by external datasets.

Options:
  --source-workspace DIR  AISHELL s5 workspace containing extractor/configs.
  --base-bundle DIR       Existing AISHELL TDNN baseline bundle.
  --output-root DIR       Bundle output root.
  --bundle-id ID          Output bundle directory name.
  --force                 Replace an existing output bundle.
  -h, --help              Show help.
EOF
}

source_workspace="/opt/kaldi/src/triton/tests/output/nvidia/integration-skill-cuda/20260529_172424/artifacts/aishell_s5/workspace/egs/aishell/s5"
base_bundle="/opt/kaldi-resources/aishell-s5/bundles/tdnn_sp_20260604_cuda_ref"
output_root="/opt/kaldi-resources/aishell-s5/bundles"
bundle_id="tdnn_sp_20260611_cuda_ref_ext"
force=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-workspace)
      source_workspace="$2"
      shift 2
      ;;
    --base-bundle)
      base_bundle="$2"
      shift 2
      ;;
    --output-root)
      output_root="$2"
      shift 2
      ;;
    --bundle-id)
      bundle_id="$2"
      shift 2
      ;;
    --force)
      force=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

source_workspace="${source_workspace%/}"
base_bundle="${base_bundle%/}"
output_root="${output_root%/}"
bundle_dir="$output_root/$bundle_id"
tmp_dir="$output_root/.${bundle_id}.tmp.$$"

require_path() {
  local path="$1"
  if [[ ! -e "$path" ]]; then
    echo "missing required path: $path" >&2
    exit 1
  fi
}

require_path "$base_bundle/checksums.sha256"
require_path "$base_bundle/manifest.json"
require_path "$base_bundle/exp/tri5a/graph/HCLG.fst"
require_path "$base_bundle/exp/nnet3/tdnn_sp/final.mdl"
require_path "$source_workspace/conf/mfcc_hires.conf"
require_path "$source_workspace/exp/nnet3/extractor"

if [[ -e "$bundle_dir" && "$force" != true ]]; then
  echo "bundle already exists: $bundle_dir (use --force to replace it)" >&2
  exit 1
fi

rm -rf "$tmp_dir"
mkdir -p "$tmp_dir"
trap 'rm -rf "$tmp_dir"' EXIT

cp -a "$base_bundle"/. "$tmp_dir"/
mkdir -p "$tmp_dir/conf" "$tmp_dir/exp/nnet3"
cp -a "$source_workspace/conf/mfcc_hires.conf" "$tmp_dir/conf/"
rm -rf "$tmp_dir/exp/nnet3/extractor"
cp -a "$source_workspace/exp/nnet3/extractor" "$tmp_dir/exp/nnet3/"

generated_at="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
cat > "$tmp_dir/asr-enhancement.json" <<EOF
{
  "bundle_id": "$bundle_id",
  "base_bundle": "$base_bundle",
  "source_workspace": "$source_workspace",
  "generated_at_utc": "$generated_at",
  "added_paths": [
    "conf/mfcc_hires.conf",
    "exp/nnet3/extractor"
  ],
  "purpose": "AISHELL TDNN external ASR data-dir decode with fresh hires features and online iVectors"
}
EOF

(
  cd "$tmp_dir"
  find . -type f ! -name checksums.sha256 ! -name bundle.size -print0 \
    | sort -z \
    | xargs -0 sha256sum > checksums.sha256
)

rm -rf "$bundle_dir"
mv "$tmp_dir" "$bundle_dir"
trap - EXIT
du -sh "$bundle_dir" > "$bundle_dir/bundle.size"

echo "created enhanced AISHELL TDNN ASR bundle:"
echo "$bundle_dir"
cat "$bundle_dir/bundle.size"
