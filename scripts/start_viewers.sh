#!/usr/bin/env bash
# Start fast view (8082), v1 target, v1 dashboard (8083).  No camera.
set +e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
source "$REPO/deploy/env.sh"

if [ ! -f "$REPO/install/setup.bash" ]; then
  echo "workspace not built; run scripts/build.sh first" >&2
  exit 1
fi
source "$REPO/install/setup.bash"

if curl -sf --max-time 1 http://localhost:8082/ >/dev/null; then
  echo "8082 already in use; stop the existing demo first" >&2
  exit 1
fi
if curl -sf --max-time 1 http://localhost:8083/ >/dev/null; then
  echo "8083 already in use; stop the existing demo first" >&2
  exit 1
fi

start_proc() {
  local name="$1"
  local cmd="$2"
  local pidfile="$REPO/logs/$name.pid"
  if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "$name already running pid $(cat "$pidfile")"
    return 0
  fi
  setsid nohup bash -lc "$cmd" >>"$REPO/logs/$name.log" 2>&1 < /dev/null &
  echo $! >"$pidfile"
  echo "started $name pid $(cat "$pidfile")"
}

start_proc fast "$REPO/deploy/run_hoop_fast.sh"
sleep 1
start_proc target "$REPO/deploy/run_hoop_target.sh"
sleep 1
start_proc dashboard "$REPO/deploy/run_hoop_dashboard.sh"

for i in $(seq 1 20); do
  if curl -sf --max-time 1 http://localhost:8083/ >/dev/null; then break; fi
  sleep 1
done

echo "fast view : http://localhost:8082/"
echo "dashboard : http://localhost:8083/"
echo "target    : /perception/hoop_target"
