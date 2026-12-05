#!/usr/bin/env bash
# One-click live demo: camera + fast view + v1 target + dashboard.
set +e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
source "$REPO/deploy/env.sh"

if [ ! -f "$REPO/install/setup.bash" ]; then
  echo "building workspace..."
  "$REPO/scripts/build.sh" || exit 1
fi
source "$REPO/install/setup.bash"

# Do not silently coexist with an already-installed systemd demo.
if curl -sf --max-time 1 http://localhost:8083/ >/dev/null; then
  echo "8083 already in use; stop the existing demo first" >&2
  exit 1
fi

if ! pgrep -f astra_camera_node >/dev/null; then
  setsid nohup bash -lc "$REPO/deploy/run_hoop_camera.sh" >>"$REPO/logs/camera.log" 2>&1 < /dev/null &
  echo $! >"$REPO/logs/camera.pid"
  echo "started camera pid $(cat "$REPO/logs/camera.pid")"
  for i in $(seq 1 25); do
    if ros2 topic list 2>/dev/null | grep -q '^/astra_s/color/image_raw$'; then break; fi
    sleep 1
  done
else
  echo "camera already running"
fi

"$REPO/scripts/start_viewers.sh"
