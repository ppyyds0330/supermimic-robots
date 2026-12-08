#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd -- "$TASK_ROOT/../.." && pwd)"
export X2_SOURCE_ROOT="${X2_SOURCE_ROOT:-$PROJECT_ROOT/.deps/x2}"
PYTHON_BIN="${SUPERMIMIC_PYTHON:-$X2_SOURCE_ROOT/supermimic/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo 'Set SUPERMIMIC_PYTHON to the prepared Python 3.13 environment, or run setup_environment.sh.' >&2
  exit 2
fi
export PYTHONPATH="$TASK_ROOT/training:$X2_SOURCE_ROOT/supermimic/src:$X2_SOURCE_ROOT/mjlab_research/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PROJECT_ROOT/.cache"
export TORCHINDUCTOR_CACHE_DIR="$PROJECT_ROOT/.cache/torchinductor"
export TRITON_CACHE_DIR="$PROJECT_ROOT/.cache/triton"
export WANDB_MODE=offline WANDB_SILENT=true
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd "$TASK_ROOT"
exec "$PYTHON_BIN" "$@"
