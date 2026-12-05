#!/usr/bin/env bash
# Replay a rosbag through the fast view + v1 target + dashboard.
# The bag must contain /astra_s/color/image_raw, camera_info, /tf, /tf_static.
set +e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
source "$REPO/deploy/env.sh"
BAG="${1:-}"
if [ -z "$BAG" ] || [ ! -e "$BAG" ]; then
  echo "usage: scripts/replay_bag.sh <bag_dir_or_mcap>" >&2
  exit 2
fi
if pgrep -f astra_camera_node >/dev/null; then
  echo "camera is running; stop it before replaying a bag" >&2
  exit 1
fi

"$REPO/scripts/start_viewers.sh"
echo "playing $BAG"
ros2 bag play "$BAG" --clock
