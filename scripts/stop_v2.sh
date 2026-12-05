#!/usr/bin/env bash
set +e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
for name in dashboard_v2 target_v2; do
  pidfile="$REPO/logs/$name.pid"
  [ -f "$pidfile" ] || continue
  pid="$(cat "$pidfile")"
  kill "$pid" 2>/dev/null
  sleep 0.3
  kill -9 "$pid" 2>/dev/null
  rm -f "$pidfile"
  echo "stopped $name"
done
