#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: build-mgb2-arabic-m9-bundle.sh [options]

Create a Kaldi M9 MGB-2 Arabic Chain ASR bundle for migrated backend
validation. The script only assembles published model artifacts and validates
or builds the decode graph. It does not run training, alignment, tree building,
chain training, or language-model training.

Options:
  --resource-root DIR  ASR resource root containing or receiving the M9 tarball.
  --kaldi-root DIR     Built Kaldi checkout used for mkgraph.sh.
  --output-dir DIR     Output bundle directory.
  --model-tar FILE     0009_arabic_mgb2.tar.gz path.
  --source-url URL     Official model tarball URL.
  --force              Replace an existing output bundle.
  -h, --help           Show help.
EOF
}

resource_root="/opt/kaldi-resources/asr-test-resources"
kaldi_root="/opt/kaldi"
output_dir=""
model_tar=""
source_url="https://kaldi-asr.org/models/9/0009_arabic_mgb2.tar.gz"
force=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --resource-root)
      resource_root="$2"
      shift 2
      ;;
    --kaldi-root)
      kaldi_root="$2"
      shift 2
      ;;
    --output-dir)
      output_dir="$2"
      shift 2
      ;;
    --model-tar)
      model_tar="$2"
      shift 2
      ;;
    --source-url)
      source_url="$2"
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

resource_root="${resource_root%/}"
kaldi_root="${kaldi_root%/}"
if [[ -z "$output_dir" ]]; then
  output_dir="$resource_root/models/kaldi_official/mgb2_arabic"
fi
output_dir="${output_dir%/}"
if [[ -z "$model_tar" ]]; then
  model_tar="$resource_root/0009_arabic_mgb2.tar.gz"
fi

model_dir="exp/chain_mer80/tdnn_lstm_1a_sp_bi"
extractor_dir="exp/nnet3_mer80/extractor"
lang_dir="data/lang"
graph_dir="exp/chain_mer80/graph"

tmp_dir="$(dirname "$output_dir")/.mgb2_arabic_m9.$$.tmp"
extract_dir="$tmp_dir/extract"
bundle_dir="$tmp_dir/bundle"

require_path() {
  local path="$1"
  if [[ ! -e "$path" ]]; then
    echo "missing required path: $path" >&2
    exit 1
  fi
}

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "missing required file: $path" >&2
    exit 1
  fi
}

require_path "$kaldi_root/egs/mgb2_arabic/s5/conf/mfcc.conf"
require_path "$kaldi_root/egs/mgb2_arabic/s5/conf/mfcc_hires.conf"
require_path "$kaldi_root/egs/mgb2_arabic/s5/conf/decode.config"
require_path "$kaldi_root/egs/mgb2_arabic/s5/local/score.sh"
require_path "$kaldi_root/egs/wsj/s5/utils/mkgraph.sh"
require_path "$kaldi_root/tools/config/common_path.sh"

mkdir -p "$resource_root"
if [[ ! -s "$model_tar" ]]; then
  echo "downloading Kaldi M9 MGB-2 Arabic model:"
  echo "$source_url"
  curl -L --fail --retry 10 --retry-all-errors --retry-delay 5 --continue-at - --output "$model_tar" "$source_url"
elif ! gzip -t "$model_tar" >/dev/null 2>&1; then
  echo "cached MGB-2 Arabic tarball is incomplete; resuming download:"
  echo "$model_tar"
  curl -L --fail --retry 10 --retry-all-errors --retry-delay 5 --continue-at - --output "$model_tar" "$source_url"
fi
require_file "$model_tar"
gzip -t "$model_tar"

if [[ -e "$output_dir" && "$force" != true ]]; then
  echo "bundle already exists: $output_dir (use --force to replace it)" >&2
  exit 1
fi

rm -rf "$tmp_dir"
mkdir -p "$extract_dir" "$bundle_dir"
trap 'rm -rf "$tmp_dir"' EXIT

tar -xzf "$model_tar" -C "$extract_dir"

model_final="$(find "$extract_dir" -path "*/$model_dir/final.mdl" -type f | sort | head -n 1)"
if [[ -z "$model_final" ]]; then
  echo "missing required MGB-2 model path inside tarball: $model_dir/final.mdl" >&2
  exit 1
fi
source_root="${model_final%/$model_dir/final.mdl}"

for rel in \
  "$model_dir/final.mdl" \
  "$model_dir/tree" \
  "$model_dir/cmvn_opts" \
  "$model_dir/configs" \
  "$extractor_dir/final.ie" \
  "$lang_dir/words.txt"; do
  require_path "$source_root/$rel"
done

mkdir -p "$bundle_dir/conf"
cp -a "$kaldi_root/egs/mgb2_arabic/s5/conf/mfcc.conf" "$bundle_dir/conf/"
cp -a "$kaldi_root/egs/mgb2_arabic/s5/conf/mfcc_hires.conf" "$bundle_dir/conf/"
cp -a "$kaldi_root/egs/mgb2_arabic/s5/conf/decode.config" "$bundle_dir/conf/"

mkdir -p "$bundle_dir/data" "$bundle_dir/exp/chain_mer80" "$bundle_dir/exp/nnet3_mer80"
cp -a "$source_root/$lang_dir" "$bundle_dir/$lang_dir"
cp -a "$source_root/$extractor_dir" "$bundle_dir/$extractor_dir"
cp -a "$source_root/$model_dir" "$bundle_dir/$model_dir"
if [[ -d "$source_root/$graph_dir" ]]; then
  cp -a "$source_root/$graph_dir" "$bundle_dir/$graph_dir"
fi

ln -s "$kaldi_root/egs/wsj/s5/utils" "$bundle_dir/utils"
ln -s "$kaldi_root/egs/wsj/s5/steps" "$bundle_dir/steps"
cp -a "$kaldi_root/egs/mgb2_arabic/s5/local" "$bundle_dir/local"
cat > "$bundle_dir/path.sh" <<EOF
export KALDI_ROOT="$kaldi_root"
[ -f "\$KALDI_ROOT/tools/env.sh" ] && . "\$KALDI_ROOT/tools/env.sh"
export PATH="\$PWD/utils/:\$KALDI_ROOT/tools/openfst/bin:\$PWD:\$PATH"
[ ! -f "\$KALDI_ROOT/tools/config/common_path.sh" ] && echo >&2 "missing \$KALDI_ROOT/tools/config/common_path.sh" && exit 1
. "\$KALDI_ROOT/tools/config/common_path.sh"
export LD_LIBRARY_PATH="/opt/kaldi-resources/lib:\$KALDI_ROOT/src/lib:\$KALDI_ROOT/src/triton/generated/cudamatrix:\$KALDI_ROOT/src/triton/generated/cudafeat:\$KALDI_ROOT/src/triton/generated/cudadecoder:\$KALDI_ROOT/src/triton/generated/chain:\${LD_LIBRARY_PATH:-}"
export LC_ALL=C
EOF
cat > "$bundle_dir/cmd.sh" <<'EOF'
export train_cmd=run.pl
export decode_cmd=run.pl
export mkgraph_cmd=run.pl
EOF

if [[ ! -f "$bundle_dir/$graph_dir/HCLG.fst" ]]; then
  (
    cd "$bundle_dir"
    . ./path.sh
    utils/mkgraph.sh --left-biphone --self-loop-scale 1.0 \
      "$lang_dir" \
      "$model_dir" \
      "$graph_dir"
  )
fi

for rel in \
  "conf/mfcc.conf" \
  "conf/mfcc_hires.conf" \
  "conf/decode.config" \
  "$lang_dir/words.txt" \
  "$extractor_dir/final.ie" \
  "$model_dir/final.mdl" \
  "$model_dir/tree" \
  "$model_dir/cmvn_opts" \
  "$model_dir/configs" \
  "$graph_dir/HCLG.fst" \
  "$graph_dir/words.txt" \
  "$graph_dir/phones/word_boundary.int"; do
  require_path "$bundle_dir/$rel"
done

rm -f "$bundle_dir/path.sh" "$bundle_dir/cmd.sh" "$bundle_dir/utils" "$bundle_dir/steps"

generated_at="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
model_sha="$(sha256sum "$model_tar" | awk '{print $1}')"
graph_sha="$(sha256sum "$bundle_dir/$graph_dir/HCLG.fst" | awk '{print $1}')"
cat > "$bundle_dir/manifest.json" <<EOF
{
  "bundle": "mgb2_arabic_m9_chain_tdnn_lstm",
  "source": "https://kaldi-asr.org/models/m9",
  "source_url": "$source_url",
  "generated_at_utc": "$generated_at",
  "kaldi_root": "$kaldi_root",
  "model_dir": "$model_dir",
  "extractor_dir": "$extractor_dir",
  "language_dir": "$lang_dir",
  "graph_dir": "$graph_dir",
  "tarballs": {
    "mgb2_arabic_m9": {
      "path": "$model_tar",
      "url": "$source_url",
      "sha256": "$model_sha"
    }
  },
  "graph": {
    "path": "$graph_dir/HCLG.fst",
    "sha256": "$graph_sha"
  },
  "decode_template": "steps/nnet3/decode.sh --num-threads 4 --acwt 1.0 --post-decode-acwt 10.0 --extra-left-context 50 --extra-right-context 0 --frames-per-chunk 150 --online-ivector-dir exp/nnet3_mer80/ivectors_<dataset>_hires --scoring-opts \"--min-lmwt 5 --max-lmwt 15\" $graph_dir data/<dataset>_hires $model_dir/decode_<dataset>_<backend>_mgb2",
  "scoring_note": "FLEURS Arabic is scored through local/score.sh, which uses steps/score_kaldi.sh when the exported data-dir has no STM file; use this as out-of-domain CUDA/Triton parity evidence, not as an MGB-2 quality claim."
}
EOF

(
  cd "$bundle_dir"
  find . -type f ! -name checksums.sha256 ! -name bundle.size -print0 \
    | sort -z \
    | xargs -0 sha256sum > checksums.sha256
)

rm -rf "$output_dir"
mkdir -p "$(dirname "$output_dir")"
mv "$bundle_dir" "$output_dir"
trap - EXIT
rm -rf "$tmp_dir"
du -sh "$output_dir" > "$output_dir/bundle.size"

echo "created MGB-2 Arabic M9 Chain ASR bundle:"
echo "$output_dir"
cat "$output_dir/bundle.size"
