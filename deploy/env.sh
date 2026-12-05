#!/usr/bin/env bash
# Common environment for all launch scripts.
set +e

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO
export HOOP_MODEL="${HOOP_MODEL:-$REPO/models/hoop.onnx}"
export ROS_DISTRO="${ROS_DISTRO:-jazzy}"

source "/opt/ros/$ROS_DISTRO/setup.bash" >/dev/null 2>&1
if [ -f "$REPO/install/setup.bash" ]; then
  source "$REPO/install/setup.bash" >/dev/null 2>&1
fi

# Prefer an existing CUDA-enabled venv for the fast view/target, but fall back
# to system Python.  Set HOOP_PY to override.
if [ -n "${HOOP_PY:-}" ]; then
  PY="$HOOP_PY"
elif [ -x "$HOME/venvs/hoop/bin/python" ]; then
  PY="$HOME/venvs/hoop/bin/python"
else
  PY="python3"
fi
export PY

NV="$HOME/venvs/hoop/lib/python3.12/site-packages/nvidia"
if [ -d "$NV" ]; then
  NV_PATH="$(find "$NV" -name '*.so*' -printf '%h\n' 2>/dev/null | sort -u | paste -sd:)"
  export LD_LIBRARY_PATH="$NV_PATH:/opt/ros/$ROS_DISTRO/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  export LD_LIBRARY_PATH="/opt/ros/$ROS_DISTRO/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

mkdir -p "$REPO/logs" "$REPO/bags"
