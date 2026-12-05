#!/usr/bin/env bash
# Start the experimental v2 (RANSAC ellipse + depth) on 8084.
# v1 must be running because v2 consumes the base_link TF published by v1.
set +e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
source "$REPO/deploy/env.sh"
source "$REPO/install/setup.bash"

if ! curl -sf --max-time 1 http://localhost:8083/ >/dev/null; then
  echo "v1 is not running; start scripts/start_live.sh first" >&2
  exit 1
fi
if curl -sf --max-time 1 http://localhost:8084/ >/dev/null; then
  echo "8084 already in use" >&2
  exit 1
fi

start_proc() {
  local name="$1"
  local cmd="$2"
  local pidfile="$REPO/logs/$name.pid"
  if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then return 0; fi
  setsid nohup bash -lc "$cmd" >>"$REPO/logs/$name.log" 2>&1 < /dev/null &
  echo $! >"$pidfile"
  echo "started $name pid $(cat "$pidfile")"
}

start_proc target_v2 "$REPO/deploy/run_hoop_target_v2.sh"
sleep 1
start_proc dashboard_v2 "$REPO/deploy/run_hoop_dashboard_v2.sh"
for i in $(seq 1 20); do
  curl -sf --max-time 1 http://localhost:8084/ >/dev/null && break
  sleep 1
done
echo "v2 dashboard: http://localhost:8084/"
echo "v2 topic    : /perception/hoop_target_v2"
