#!/usr/bin/env bash
set -e

# Setup cuDNN runtime path if present in local venv
export NO_ALBUMENTATIONS_UPDATE=1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for _cudnn in "$SCRIPT_DIR"/.venv/lib/python*/site-packages/nvidia/cudnn/lib; do
    if [ -d "$_cudnn" ]; then
        export LD_LIBRARY_PATH="$_cudnn:${LD_LIBRARY_PATH:-}"
    fi
done

PY_CMD=("python")
if [ -z "$VIRTUAL_ENV" ] && command -v uv &>/dev/null; then
    PY_CMD=("uv" "run" "python")
fi

FAMILY="${1:-rtmdet}"
if [ "$FAMILY" = "rtmdet" ] || [ "$FAMILY" = "yolox" ] || [ "$FAMILY" = "nanodet_plus" ]; then
    shift || true
    exec "${PY_CMD[@]}" "$SCRIPT_DIR/export_scripts/$FAMILY/export.py" "$@"
elif [ "$FAMILY" = "python" ]; then
    shift
    exec "${PY_CMD[@]}" "$@"
elif [[ "$FAMILY" == *.py ]]; then
    SCRIPT="$FAMILY"
    shift
    exec "${PY_CMD[@]}" "$SCRIPT" "$@"
else
    exec "${PY_CMD[@]}" "$SCRIPT_DIR/export_scripts/rtmdet/export.py" "$@"
fi
