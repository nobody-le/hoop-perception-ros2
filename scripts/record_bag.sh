#!/usr/bin/env bash
# Record the full live stack into a rosbag2 directory.
set +e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
source "$REPO/deploy/env.sh"
OUT="${1:-$REPO/bags/hoop_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$(dirname "$OUT")"
echo "recording to $OUT"
ros2 bag record -o "$OUT" \
  /astra_s/color/image_raw \
  /astra_s/color/camera_info \
  /astra_s/depth/image_raw \
  /astra_s/depth/camera_info \
  /tf /tf_static \
  /perception/hoop_target \
  /perception/hoop_target_v2
