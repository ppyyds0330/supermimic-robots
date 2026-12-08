set -euo pipefail
P="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$P"
exec "$P/vendor/soma-retargeter/.venv/bin/python" "$P/scripts/retarget_bones_x2.py" --out "$P/data/packed/x2_bones_all_50hz" --window 2048 --batch-size 512 --resume
