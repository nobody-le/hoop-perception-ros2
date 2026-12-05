#!/usr/bin/env bash
# Optional: install the v1 stack as systemd services (v2 stays disabled).
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
USER_NAME="$(id -un)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

for unit in hoop-camera hoop-fast hoop-target hoop-dashboard hoop-target-v2 hoop-dashboard-v2; do
  sed -e "s#__REPO__#$REPO#g" -e "s#__USER__#$USER_NAME#g" \
    "$REPO/systemd/$unit.service.in" >"$TMP/$unit.service"
  sudo install -m 644 "$TMP/$unit.service" "/etc/systemd/system/$unit.service"
done

if grep -qi microsoft /proc/version 2>/dev/null; then
  echo vhci_hcd | sudo tee /etc/modules-load.d/hoop.conf >/dev/null
fi

sudo systemctl daemon-reload
sudo systemctl enable hoop-camera hoop-fast hoop-target hoop-dashboard
echo "installed. start with:"
echo "  sudo systemctl start hoop-camera hoop-fast hoop-target hoop-dashboard"
echo "  open http://localhost:8083/"
echo "v2 units are installed but not enabled; enable manually if wanted."
