set -euo pipefail
P="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /etc/network_turbo >/dev/null 2>&1
export UV_CACHE_DIR="$P/.cache/uv"
cd "$P/vendor/soma-retargeter"
"$P/.tools/uv" venv --python /root/miniconda3/bin/python .venv
"$P/.tools/uv" sync --frozen
.venv/bin/python - <<'CHECK'
import warp as wp,newton,numpy,sys
wp.init()
print('RETARGET_ENV_READY',sys.version,numpy.__version__,wp.__version__)
print(wp.get_devices())
CHECK
