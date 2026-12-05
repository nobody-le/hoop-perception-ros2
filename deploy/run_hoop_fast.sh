#!/usr/bin/env bash
set +e
source "$(dirname "$0")/env.sh"
exec "$PY" "$REPO/demo/hoop_live_fast.py"
