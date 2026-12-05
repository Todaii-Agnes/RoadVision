#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == workshop || "${1:-}" == calibrate ]]; then
    program=yolotracker.py
    if [[ "$1" == calibrate ]]; then
        program=gimbal_calibration.py
    fi
    cd "$HOME/gimbal"
    if [[ ! -f "$program" || ! -x .venv/bin/python ]]; then
        echo "Thiếu $program hoặc môi trường Python của BTC trong ~/gimbal." >&2
        exit 1
    fi
    source .venv/bin/activate
    exec python -u "$program"
    exec python -u "$program"
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec .venv/bin/python -u demo.py "$@"
