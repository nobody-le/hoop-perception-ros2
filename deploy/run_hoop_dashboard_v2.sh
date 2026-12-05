#!/usr/bin/env bash
set +e
source "$(dirname "$0")/env.sh"
exec python3 "$REPO/demo/hoop_dashboard_v2.py"
