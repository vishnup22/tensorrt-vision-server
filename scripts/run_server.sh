#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${HOME}/tensorrt-env/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/tensorrt-env/bin/activate"
fi

TENSORRT_LIBS="$(
python3 - <<'PY'
import site
from pathlib import Path

for root in site.getsitepackages():
    candidate = Path(root) / "tensorrt_libs"
    if candidate.is_dir():
        print(candidate)
        break
PY
)"

if [[ -z "${TENSORRT_LIBS}" ]]; then
    echo "Could not find pip tensorrt_libs. Install with: pip install tensorrt-cu12==11.0.0.114"
    exit 1
fi

export LD_LIBRARY_PATH="${TENSORRT_LIBS}:/usr/local/cuda-12.4/lib64:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export TRT_ENGINE_PATH="${TRT_ENGINE_PATH:-${PROJECT_DIR}/model/resnet50.engine}"

cd "${PROJECT_DIR}"
exec ./build/trt_server "$@"
