#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../../.." && pwd)"

export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
ascend_venv="${ASCEND_VENV:-/opt/venv-ascend}"
if [[ -f "$ascend_venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ascend_venv/bin/activate"
fi

if [[ -f /usr/local/Ascend/cann-8.5.0/set_env.sh ]]; then
  set +u
  # shellcheck disable=SC1091
  source /usr/local/Ascend/cann-8.5.0/set_env.sh
  set -u
elif [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  set +u
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  set -u
fi

export PATH="/usr/local/Ascend/cann-8.5.0/bin:/usr/local/Ascend/cann-8.5.0/aarch64-linux/bin:/usr/local/Ascend/cann-8.5.0/compiler/bin:/usr/local/Ascend/cann-8.5.0/toolkit/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/local/Ascend/cann-8.5.0/aarch64-linux/lib64:/usr/local/Ascend/cann-8.5.0/lib64:${LD_LIBRARY_PATH:-}"
export TRITON_ALLOW_NON_CONSTEXPR_GLOBALS="${TRITON_ALLOW_NON_CONSTEXPR_GLOBALS:-1}"

hash -r
cd "${REPO_ROOT}"
exec python src/triton/tests/platform-test/ascend/dispatch-test/dispatch-test-launch.py "$@"
