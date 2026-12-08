set -euo pipefail
P="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export UV_CACHE_DIR="$P/.cache/uv"
cd "$P/vendor/soma-retargeter"
"$P/.tools/uv" pip install --python .venv/bin/python --no-deps "$P/.cache/warp_lang-1.16.0-py3-none-manylinux_2_28_x86_64.whl"
"$P/.tools/uv" sync --frozen --inexact --no-install-package warp-lang
.venv/bin/python "$P/scripts/configure_x2.py"
.venv/bin/python app/bvh_to_csv_converter.py --config "$P/configs/pilot.json"
