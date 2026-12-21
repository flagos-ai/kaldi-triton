#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: build-librispeech-m13-bundle.sh [options]

Create a Kaldi m13 LibriSpeech Chain 1d ASR bundle for migrated backend
validation. The script only assembles published model artifacts and builds the
decode graph. It does not run training, alignment, tree building, chain
training, or language-model training.

Options:
  --resource-root DIR  ASR resource root containing the m13 tarballs.
  --kaldi-root DIR     Built Kaldi checkout used for mkgraph.sh.
  --output-dir DIR     Output bundle directory.
  --chain-tar FILE     0013_librispeech_v1_chain.tar.gz path.
  --lm-tar FILE        0013_librispeech_v1_lm.tar.gz path.
  --extractor-tar FILE 0013_librispeech_v1_extractor.tar.gz path.
  --force              Replace an existing output bundle.
  -h, --help           Show help.
EOF
}

resource_root="/opt/kaldi-resources/asr-test-resources"
kaldi_root="/opt/kaldi"
output_dir=""
chain_tar=""
lm_tar=""
extractor_tar=""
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
    --chain-tar)
      chain_tar="$2"
      shift 2
      ;;
    --lm-tar)
      lm_tar="$2"
      shift 2
      ;;
    --extractor-tar)
      extractor_tar="$2"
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
  output_dir="$resource_root/models/kaldi_official/librispeech"
fi
output_dir="${output_dir%/}"
if [[ -z "$chain_tar" ]]; then
  chain_tar="$resource_root/0013_librispeech_v1_chain.tar.gz"
fi
if [[ -z "$lm_tar" ]]; then
  lm_tar="$resource_root/0013_librispeech_v1_lm.tar.gz"
fi
if [[ -z "$extractor_tar" ]]; then
  extractor_tar="$resource_root/0013_librispeech_v1_extractor.tar.gz"
fi

tmp_dir="$(dirname "$output_dir")/.librispeech_m13.$$.tmp"

require_path() {
  local path="$1"
  if [[ ! -e "$path" ]]; then
    echo "missing required path: $path" >&2
    exit 1
  fi
}

require_path "$chain_tar"
require_path "$lm_tar"
require_path "$extractor_tar"
require_path "$kaldi_root/egs/librispeech/s5/conf/mfcc_hires.conf"
require_path "$kaldi_root/egs/librispeech/s5/conf/decode.config"
require_path "$kaldi_root/egs/wsj/s5/utils/mkgraph.sh"
require_path "$kaldi_root/tools/config/common_path.sh"

if [[ -e "$output_dir" && "$force" != true ]]; then
  echo "bundle already exists: $output_dir (use --force to replace it)" >&2
  exit 1
fi

rm -rf "$tmp_dir"
mkdir -p "$tmp_dir"
trap 'rm -rf "$tmp_dir"' EXIT

tar -xzf "$chain_tar" -C "$tmp_dir"
tar -xzf "$lm_tar" -C "$tmp_dir"
tar -xzf "$extractor_tar" -C "$tmp_dir"

mkdir -p "$tmp_dir/conf"
cp -a "$kaldi_root/egs/librispeech/s5/conf/mfcc_hires.conf" "$tmp_dir/conf/"
cp -a "$kaldi_root/egs/librispeech/s5/conf/decode.config" "$tmp_dir/conf/"

ln -s "$kaldi_root/egs/wsj/s5/utils" "$tmp_dir/utils"
ln -s "$kaldi_root/egs/wsj/s5/steps" "$tmp_dir/steps"
cat > "$tmp_dir/path.sh" <<EOF
export KALDI_ROOT="$kaldi_root"
[ -f "\$KALDI_ROOT/tools/env.sh" ] && . "\$KALDI_ROOT/tools/env.sh"
export PATH="\$PWD/utils/:\$KALDI_ROOT/tools/openfst/bin:\$PWD:\$PATH"
[ ! -f "\$KALDI_ROOT/tools/config/common_path.sh" ] && echo >&2 "missing \$KALDI_ROOT/tools/config/common_path.sh" && exit 1
. "\$KALDI_ROOT/tools/config/common_path.sh"
export LD_LIBRARY_PATH="/opt/kaldi-resources/lib:\$KALDI_ROOT/src/lib:\$KALDI_ROOT/src/triton/generated/cudamatrix:\$KALDI_ROOT/src/triton/generated/cudafeat:\$KALDI_ROOT/src/triton/generated/cudadecoder:\$KALDI_ROOT/src/triton/generated/chain:\${LD_LIBRARY_PATH:-}"
export LC_ALL=C
EOF
cat > "$tmp_dir/cmd.sh" <<'EOF'
export train_cmd=run.pl
export decode_cmd=run.pl
export mkgraph_cmd=run.pl
EOF

(
  cd "$tmp_dir"
  . ./path.sh
  utils/mkgraph.sh --self-loop-scale 1.0 --remove-oov \
    data/lang_test_tgsmall \
    exp/chain_cleaned/tdnn_1d_sp \
    exp/chain_cleaned/tdnn_1d_sp/graph_tgsmall
)

require_path "$tmp_dir/exp/chain_cleaned/tdnn_1d_sp/graph_tgsmall/HCLG.fst"
require_path "$tmp_dir/exp/chain_cleaned/tdnn_1d_sp/graph_tgsmall/words.txt"
require_path "$tmp_dir/exp/chain_cleaned/tdnn_1d_sp/final.mdl"
require_path "$tmp_dir/exp/nnet3_cleaned/extractor/final.ie"
require_path "$tmp_dir/data/lang_test_tgsmall/words.txt"

rm -f "$tmp_dir/path.sh" "$tmp_dir/cmd.sh" "$tmp_dir/utils" "$tmp_dir/steps"

generated_at="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
chain_sha="$(sha256sum "$chain_tar" | awk '{print $1}')"
lm_sha="$(sha256sum "$lm_tar" | awk '{print $1}')"
extractor_sha="$(sha256sum "$extractor_tar" | awk '{print $1}')"
cat > "$tmp_dir/manifest.json" <<EOF
{
  "bundle": "librispeech_m13_chain_1d",
  "source": "https://kaldi-asr.org/models/m13",
  "generated_at_utc": "$generated_at",
  "kaldi_root": "$kaldi_root",
  "tarballs": {
    "chain": {
      "path": "$chain_tar",
      "sha256": "$chain_sha"
    },
    "lm": {
      "path": "$lm_tar",
      "sha256": "$lm_sha"
    },
    "extractor": {
      "path": "$extractor_tar",
      "sha256": "$extractor_sha"
    }
  },
  "generated_paths": [
    "exp/chain_cleaned/tdnn_1d_sp/graph_tgsmall/HCLG.fst"
  ],
  "decode_template": "steps/nnet3/decode.sh --acwt 1.0 --post-decode-acwt 10.0 --online-ivector-dir exp/nnet3_cleaned/ivectors_<dataset>_hires exp/chain_cleaned/tdnn_1d_sp/graph_tgsmall data/<dataset>_hires exp/chain_cleaned/tdnn_1d_sp/decode_<dataset>_<backend>_tgsmall"
}
EOF

(
  cd "$tmp_dir"
  find . -type f ! -name checksums.sha256 ! -name bundle.size -print0 \
    | sort -z \
    | xargs -0 sha256sum > checksums.sha256
)

rm -rf "$output_dir"
mkdir -p "$(dirname "$output_dir")"
mv "$tmp_dir" "$output_dir"
trap - EXIT
du -sh "$output_dir" > "$output_dir/bundle.size"

echo "created LibriSpeech m13 Chain 1d ASR bundle:"
echo "$output_dir"
cat "$output_dir/bundle.size"
