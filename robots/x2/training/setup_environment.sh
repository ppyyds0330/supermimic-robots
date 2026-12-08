#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd -- "$TASK_ROOT/../.." && pwd)"
export X2_SOURCE_ROOT="${X2_SOURCE_ROOT:-$PROJECT_ROOT/.deps/x2}"
mkdir -p "$X2_SOURCE_ROOT"

restore_source() {
  local name="$1" remote="$2" revision="$3"
  local destination="$X2_SOURCE_ROOT/$name"
  if [[ -d "$destination" ]]; then
    return
  fi
  local staging
  staging="$(mktemp -d "$X2_SOURCE_ROOT/.${name}.XXXXXX")"
  git -c core.autocrlf=false clone "$remote" "$staging"
  git -C "$staging" checkout --detach "$revision"
  git -C "$staging" apply "$TASK_ROOT/training/configs/$name-final.patch"
  mv -- "$staging" "$destination"
}

restore_source supermimic https://github.com/HybridRobotics/supermimic.git 5fb92297ab4fe3d86629d9f0c635334791bb0d5f
restore_source mjlab_research https://github.com/HybridRobotics/mjlab_research.git 379c55e88b1dec73f93943e524a879b2ebbf45c5
python3 "$TASK_ROOT/training/source_contract.py"
command -v uv >/dev/null || { echo 'Install uv first.' >&2; exit 2; }
# This restores the upstream lockfile environment. Compare it with the actual
# successful-run package inventory before performing a new training smoke test.
uv sync --project "$X2_SOURCE_ROOT/supermimic" --frozen --python 3.13 --no-dev
bash "$TASK_ROOT/training/run_python.sh" training/source_contract.py
echo 'Dependencies restored from uv.lock. Run the documented smoke before new training.'
