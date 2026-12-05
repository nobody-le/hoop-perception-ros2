#!/usr/bin/env bash
set +e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
"$REPO/scripts/stop_viewers.sh"
pidfile="$REPO/logs/camera.pid"
if [ -f "$pidfile" ]; then
  pid="$(cat "$pidfile")"
  kill "$pid" 2>/dev/null
  sleep 1
  kill -9 "$pid" 2>/dev/null
  rm -f "$pidfile"
  echo "stopped camera"
fi
