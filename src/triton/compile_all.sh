#!/usr/bin/env bash
# Unified AOT compilation entry for Kaldi Triton backends.
#
# Usage:
#   cd src/triton
#   bash compile_all.sh [--platform auto|nvidia|ascend|hygon|cambricon|t-head|mtt] [--sm 80] [--venv /path/to/venv]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLATFORM="${KALDI_AOT_PLATFORM:-auto}"
VENV="${VENV:-}"
SM="${SM:-}"
PYTHON_BIN="${PYTHON:-python}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --platform) PLATFORM="$2"; shift 2 ;;
    --sm) SM="$2"; shift 2 ;;
    --venv) VENV="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

detect_platform() {
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    echo nvidia
    return
  fi
  if [[ -n "${DTKROOT:-}" || -n "${ROCM_PATH:-}" ]] || command -v hy-smi >/dev/null 2>&1 || command -v rocminfo >/dev/null 2>&1; then
    echo hygon
    return
  fi
  if [[ -n "${ASCEND_HOME_PATH:-}" || -n "${ASCEND_TOOLKIT_HOME:-}" ]] || command -v npu-smi >/dev/null 2>&1; then
    echo ascend
    return
  fi
  if [[ -n "${NEUWARE_HOME:-}" ]] || command -v cnmon >/dev/null 2>&1 || command -v cnperf-cli >/dev/null 2>&1; then
    echo cambricon
    return
  fi
  if [[ -n "${PPU_SDK:-}" || -d /usr/local/PPU_SDK/CUDA_SDK ]]; then
    echo t-head
    return
  fi
  if [[ -n "${MUSA_HOME:-}" || -n "${MUSA_PATH:-}" ]] || command -v mthreads-gmi >/dev/null 2>&1 || command -v musa_runtime_version >/dev/null 2>&1; then
    echo mtt
    return
  fi
  echo nvidia
}

if [[ "$PLATFORM" == "auto" ]]; then
  PLATFORM="$(detect_platform)"
fi

if [[ -n "$VENV" && -f "$VENV/bin/activate" ]]; then
  # shellcheck disable=SC1090
  source "$VENV/bin/activate"
  echo "[compile_all] Using venv: $VENV"
  PYTHON_BIN="${PYTHON:-python}"
else
  echo "[compile_all] WARNING: venv not found at $VENV, using current Python"
fi

verify_fused_entrypoint() {
  local aot_dir="$1"
  local platform_name="$2"
  local fused_script="$aot_dir/compile_fused_ops.py"
  if [[ ! -f "$fused_script" ]]; then
    echo "[compile_all] ERROR: $platform_name is missing the required fused_ops AOT entrypoint: $fused_script" >&2
    return 1
  fi
  echo "[compile_all] fused_ops entrypoint: $fused_script"
}

run_nvidia() {
  local aot_dir="$SCRIPT_DIR/aot/nvidia"
  local sm_arg=()
  if [[ -n "$SM" ]]; then
    sm_arg=(--sm "$SM")
  fi

  verify_fused_entrypoint "$aot_dir" "NVIDIA"
  echo "=== Kaldi Triton AOT Compile All: NVIDIA ==="
  while IFS= read -r script; do
    echo ""
    echo "=== Compiling: $(basename "${script%.py}") ==="
    "$PYTHON_BIN" "$script" "${sm_arg[@]}"
  done < <(find "$aot_dir" -maxdepth 1 -type f -name 'compile_*.py' | sort)
}

run_ascend() {
  local aot_dir="$SCRIPT_DIR/aot/ascend"
  if [[ ! -f "$aot_dir/compile_npu_rt.py" ]]; then
    echo "[compile_all] ERROR: Ascend is missing the 3-layer npu_rt AOT entrypoint: $aot_dir/compile_npu_rt.py" >&2
    return 1
  fi
  echo "=== Kaldi Triton AOT Compile All: Ascend ==="
  "$PYTHON_BIN" "$aot_dir/env_check.py"

  # Ascend uses a single 3-layer AOT entrypoint: compile_npu_rt.py builds
  # every module's pure-C-ABI npu_rt .so (embedded npubin + CANN rt
  # launcher) plus the platform-neutral ABI headers.  The former 4-layer
  # bridge compile_*.py scripts have been removed.
  echo ""
  echo "=== Compiling: npu_rt (3-layer, all modules) ==="
  "$PYTHON_BIN" "$aot_dir/compile_npu_rt.py"
}

run_hygon() {
  local aot_dir="$SCRIPT_DIR/aot/hygon"
  verify_fused_entrypoint "$aot_dir" "Hygon"
  local dtk_root="${DTKROOT:-${ROCM_PATH:-/opt/dtk-26.04.rc4}}"
  local arch="${HYGON_ARCH:-${ROCM_ARCH:-gfx936}}"
  local gcc_install_dir="${ROCM_HOST_GCC_INSTALL_DIR:-}"

  if [[ -z "$gcc_install_dir" && -f "$SCRIPT_DIR/../kaldi.mk" ]]; then
    gcc_install_dir="$(awk -F= '/^ROCM_HOST_GCC_INSTALL_DIR[[:space:]]*=/{gsub(/[[:space:]]/, "", $2); print $2; exit}' "$SCRIPT_DIR/../kaldi.mk")"
  fi

  # hipcc/dcc requires the versioned GCC installation directory containing
  # cc1 and crtbegin.o (for example .../x86_64-linux-gnu/12), not its parent
  # directory.  Historical kaldi.mk files used /11 and the previous fallback
  # stripped the version from gcc -print-libgcc-file-name; inside the HYGON
  # image this produced the opaque "does not contain a GCC installation"
  # error. Normalize configured and auto-detected paths to the newest version
  # that is actually present in the container.
  if [[ -n "$gcc_install_dir" && ! -f "$gcc_install_dir/cc1" && ! -f "$gcc_install_dir/cc1plus" ]]; then
    if [[ ! -d "$gcc_install_dir" ]]; then
      gcc_install_dir="$(dirname "$gcc_install_dir")"
    fi
    local detected_gcc_dir=""
    detected_gcc_dir="$(find "$gcc_install_dir" -mindepth 1 -maxdepth 2 -type f -name cc1 -printf '%h\n' 2>/dev/null | sort -V | tail -1)"
    [[ -n "$detected_gcc_dir" ]] && gcc_install_dir="$detected_gcc_dir"
  fi
  if [[ -z "$gcc_install_dir" ]]; then
    local libgcc_path=""
    libgcc_path="$(gcc -print-libgcc-file-name 2>/dev/null || true)"
    [[ -n "$libgcc_path" ]] && gcc_install_dir="$(dirname "$libgcc_path")"
  fi
  if [[ ! -f "$gcc_install_dir/cc1" && ! -f "$gcc_install_dir/cc1plus" ]]; then
    echo "[compile_all] ERROR: no usable GCC installation found for HYGON (resolved: $gcc_install_dir)" >&2
    return 1
  fi

  export DTKROOT="$dtk_root"
  export ROCM_PATH="${ROCM_PATH:-$dtk_root}"
  export HIP_PATH="${HIP_PATH:-$dtk_root/hip}"
  export LD_LIBRARY_PATH="$dtk_root/dcc/lib:$dtk_root/lib:$dtk_root/lib64:$dtk_root/hip/lib:${LD_LIBRARY_PATH:-}"
  if [[ -z "${TRITON_HIP_LLD_PATH:-}" ]]; then
    if [[ -x "$dtk_root/llvm/bin/ld.lld" ]]; then
      export TRITON_HIP_LLD_PATH="$dtk_root/llvm/bin/ld.lld"
    elif [[ -x "$dtk_root/dcc/bin/lld" ]]; then
      export TRITON_HIP_LLD_PATH="$dtk_root/dcc/bin/lld"
    fi
  fi

  local real_hipcc="${HIPCC_REAL:-$dtk_root/bin/hipcc}"
  local hipcc_wrapper
  hipcc_wrapper="$(mktemp "${TMPDIR:-/tmp}/kaldi-hygon-hipcc.XXXXXX")"
  cat >"$hipcc_wrapper" <<EOF
#!/usr/bin/env bash
exec "$real_hipcc" --offload-arch="$arch" --rocm-path="$dtk_root" --gcc-install-dir="$gcc_install_dir" "\$@"
EOF
  chmod +x "$hipcc_wrapper"
  trap 'rm -f "$hipcc_wrapper"' RETURN
  export HIPCC="$hipcc_wrapper"

  echo "=== Kaldi Triton AOT Compile All: Hygon ==="
  echo "[compile_all] DTKROOT=$DTKROOT"
  echo "[compile_all] arch=$arch"
  echo "[compile_all] ROCM_HOST_GCC_INSTALL_DIR=$gcc_install_dir"
  echo "[compile_all] TRITON_HIP_LLD_PATH=${TRITON_HIP_LLD_PATH:-}"
  echo "[compile_all] PYTHON=$PYTHON_BIN"

  while IFS= read -r script; do
    echo ""
    echo "=== Compiling: $(basename "${script%.py}") ==="
    "$PYTHON_BIN" "$script" --arch "$arch"
  done < <(find "$aot_dir" -maxdepth 1 -type f -name 'compile_*.py' | sort)
}

run_cambricon() {
  local aot_dir="$SCRIPT_DIR/aot/cambricon"
  verify_fused_entrypoint "$aot_dir" "Cambricon"

  echo "=== Kaldi Triton AOT Compile All: Cambricon ==="
  echo "[compile_all] NEUWARE_HOME=${NEUWARE_HOME:-}"
  echo "[compile_all] PYTHON=$PYTHON_BIN"

  while IFS= read -r script; do
    echo ""
    echo "=== Compiling: $(basename "${script%.py}") ==="
    "$PYTHON_BIN" "$script"
  done < <(find "$aot_dir" -maxdepth 1 -type f -name 'compile_*.py' ! -name 'compile_module.py' | sort)
}

run_thead() {
  local aot_dir="$SCRIPT_DIR/aot/t-head"
  verify_fused_entrypoint "$aot_dir" "T-Head"
  local sm_arg=()
  local thead_cuda="${T_HEAD_CUDA_PATH:-${CUDA_HOME:-${CUDA_PATH:-/usr/local/PPU_SDK/CUDA_SDK}}}"
  if [[ -n "$SM" ]]; then
    sm_arg=(--sm "$SM")
  fi

  export T_HEAD_CUDA_PATH="$thead_cuda"
  export CUDA_HOME="$thead_cuda"
  export CUDA_PATH="$thead_cuda"
  export PPU_SDK="${PPU_SDK:-$(dirname "$thead_cuda")}"

  echo "=== Kaldi Triton AOT Compile All: T-Head ==="
  echo "[compile_all] T_HEAD_CUDA_PATH=$T_HEAD_CUDA_PATH"
  echo "[compile_all] PPU_SDK=$PPU_SDK"
  echo "[compile_all] SM=${SM:-script default}"
  echo "[compile_all] PYTHON=$PYTHON_BIN"

  while IFS= read -r script; do
    echo ""
    echo "=== Compiling: $(basename "${script%.py}") ==="
    "$PYTHON_BIN" "$script" "${sm_arg[@]}"
  done < <(find "$aot_dir" -maxdepth 1 -type f -name 'compile_*.py' | sort)
}

run_mtt() {
  local aot_dir="$SCRIPT_DIR/aot/mtt"
  verify_fused_entrypoint "$aot_dir" "MTT"
  local arch="${MUSA_ARCH:-31}"
  arch="${arch#mp_}"
  local musa_home="${MUSA_HOME:-${MUSA_PATH:-}}"

  export MUSA_HOME="$musa_home"
  export MUSA_PATH="$musa_home"
  export MUSA_LIBDEVICE_PATH="${MUSA_LIBDEVICE_PATH:-$musa_home/mtgpu/bitcode/libdevice.31.bc}"
  local extra_ld="${KALDI_MTT_LD_LIBRARY_PATH:-}"
  if [[ -n "$musa_home" ]]; then
    extra_ld="$musa_home/lib${extra_ld:+:$extra_ld}"
  fi
  export LD_LIBRARY_PATH="${extra_ld}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PATH="$musa_home/bin:${PATH:-}"

  echo "=== Kaldi Triton AOT Compile All: MTT MUSA ==="
  echo "[compile_all] MUSA_HOME=$MUSA_HOME"
  echo "[compile_all] MUSA_ARCH=$arch"
  echo "[compile_all] MUSA_LIBDEVICE_PATH=$MUSA_LIBDEVICE_PATH"
  echo "[compile_all] PYTHON=$PYTHON_BIN"

  while IFS= read -r script; do
    echo ""
    echo "=== Compiling: $(basename "${script%.py}") ==="
    "$PYTHON_BIN" "$script" --arch "$arch"
  done < <(find "$aot_dir" -maxdepth 1 -type f -name 'compile_*.py' | sort)
}

case "$PLATFORM" in
  nvidia) run_nvidia ;;
  ascend|npu) run_ascend ;;
  hygon|hip|rocm) run_hygon ;;
  cambricon|mlu) run_cambricon ;;
  t-head|thead|ppu) run_thead ;;
  mtt|musa|mtgpu|musa-s5000) run_mtt ;;
  *) echo "Unsupported platform: $PLATFORM" >&2; exit 1 ;;
esac

echo ""
echo "=== AOT compilation complete: $PLATFORM ==="
