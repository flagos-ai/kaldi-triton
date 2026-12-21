#!/usr/bin/env bash
# Print or source Kaldi Triton release version variables.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRITON_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
KALDI_ROOT="$(cd "$TRITON_DIR/../.." && pwd)"

read_first_line() {
  local file="$1"
  IFS= read -r line < "$file"
  printf '%s' "$line"
}

parse_release_version() {
  local raw_version="$1"
  local semver_re='[0-9]+[.][0-9]+[.][0-9]+(-[0-9A-Za-z.-]+)?([+][0-9A-Za-z.-]+)?'

  if [[ "$raw_version" =~ ^kaldi-triton-($semver_re)$ ]]; then
    RELEASE_VERSION="$raw_version"
    TRITON_VERSION="${BASH_REMATCH[1]}"
  elif [[ "$raw_version" =~ ^($semver_re)$ ]]; then
    TRITON_VERSION="$raw_version"
    RELEASE_VERSION="kaldi-triton-${TRITON_VERSION}"
  else
    echo "Invalid Kaldi Triton release version in $TRITON_DIR/VERSION: $raw_version" >&2
    echo "Expected kaldi-triton-X.Y.Z, for example kaldi-triton-0.1.0" >&2
    exit 1
  fi
}

build_kaldi_base_version() {
  local version version_commit patch_number

  version="$(read_first_line "$KALDI_ROOT/src/.version")"

  if [[ -e "$KALDI_ROOT/src/.short_version" ]]; then
    printf '%s' "$version"
    return
  fi

  if [[ ! "$version" =~ ^[0-9]+[.][0-9]+$ ]]; then
    printf '%s' "$version"
    return
  fi

  if ! command -v git >/dev/null 2>&1; then
    printf '%s' "$version"
    return
  fi

  if [[ "$(git -C "$KALDI_ROOT" rev-parse --is-inside-work-tree 2>/dev/null || true)" != true ]]; then
    printf '%s' "$version"
    return
  fi

  version_commit="$(git -C "$KALDI_ROOT" log -1 --format=%H -- src/.version)"
  patch_number="$(git -C "$KALDI_ROOT" rev-list --count "${version_commit}..HEAD")"
  version="${version}.${patch_number}"

  printf '%s' "$version"
}

append_build_metadata() {
  local release_version="$1"
  local metadata="$2"

  if [[ "$release_version" == *+* ]]; then
    printf '%s+%s.%s' "${release_version%%+*}" "${release_version#*+}" "$metadata"
  else
    printf '%s+%s' "$release_version" "$metadata"
  fi
}

parse_release_version "$(read_first_line "$TRITON_DIR/VERSION")"

KALDI_BASE_VERSION="$(build_kaldi_base_version)"
GIT_HEAD="$(git -C "$KALDI_ROOT" rev-parse HEAD 2>/dev/null || printf unknown)"
GIT_SHORT="$(git -C "$KALDI_ROOT" rev-parse --short=5 HEAD 2>/dev/null || printf unknown)"

BUILD_METADATA="kaldi.${KALDI_BASE_VERSION}"
if [[ "$GIT_SHORT" != unknown ]]; then
  BUILD_METADATA="${BUILD_METADATA}.g${GIT_SHORT}"
fi
BUILD_VERSION="$(append_build_metadata "$RELEASE_VERSION" "$BUILD_METADATA")"

# Backward-compatible aliases for callers that source this helper.
KALDI_VERSION="$KALDI_BASE_VERSION"
KALDI_GIT_HEAD="$GIT_HEAD"
KALDI_GIT_SHORT="$GIT_SHORT"
KALDI_TRITON_VERSION="$RELEASE_VERSION"
KALDI_TRITON_BUILD_VERSION="$BUILD_VERSION"

export RELEASE_VERSION TRITON_VERSION KALDI_BASE_VERSION GIT_HEAD GIT_SHORT BUILD_VERSION
export KALDI_VERSION KALDI_GIT_HEAD KALDI_GIT_SHORT
export KALDI_TRITON_VERSION KALDI_TRITON_BUILD_VERSION

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  for name in RELEASE_VERSION TRITON_VERSION KALDI_BASE_VERSION GIT_HEAD GIT_SHORT BUILD_VERSION; do
    printf '%s=%q\n' "$name" "${!name}"
  done
fi
