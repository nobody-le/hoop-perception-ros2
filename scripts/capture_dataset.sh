#!/usr/bin/env bash
# Capture colour/depth frames for labelling.  Start the live camera first.
set +e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
source "$REPO/deploy/env.sh"
OUT="${1:-$HOME/hoop_dataset}"
mkdir -p "$OUT"
ros2 run hoop_yolo hoop_capture --ros-args \
  -p output_dir:="$OUT" -p period_sec:=1.0
