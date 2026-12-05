#!/usr/bin/env bash
set +e
source "$(dirname "$0")/env.sh"

export WSL_DISTRO_NAME="${WSL_DISTRO_NAME:-Ubuntu-24.04}"
if [ -z "${WSL_INTEROP:-}" ] && [ -d /run/WSL ]; then
  WSL_INTEROP="$(ls /run/WSL/*_interop 2>/dev/null | head -1)"
  export WSL_INTEROP
fi

USBIPD="/mnt/c/Program Files/usbipd-win/usbipd.exe"
BUSID="${HOOP_USB_BUSID:-5-2}"

# Optional WSL USB/IP recovery.  Harmless on native Linux.
if ! lsusb 2>/dev/null | grep -q '2bc5:0402'; then
  if command -v wsl.exe >/dev/null 2>&1; then
    if ! lsmod | grep -q '^vhci_hcd'; then
      timeout 10 wsl.exe -u root modprobe vhci_hcd >>"$REPO/logs/usbipd.log" 2>&1
      sleep 1
    fi
  fi
  if [ -x "$USBIPD" ]; then
    for i in 1 2 3 4 5 6; do
      echo "[$(date '+%F %T')] usbipd attach attempt $i busid=$BUSID" >>"$REPO/logs/usbipd.log"
      timeout 30 "$USBIPD" attach --wsl --busid "$BUSID" >>"$REPO/logs/usbipd.log" 2>&1
      sleep 3
      lsusb 2>/dev/null | grep -q '2bc5:0402' && break
    done
  fi
fi

exec ros2 launch astra_camera astra.launch.xml \
  camera_name:=astra_s enable_ir:=false enable_color:=true \
  enable_point_cloud:=false enable_depth:=true depth_registration:=true \
  >>"$REPO/logs/astra.log" 2>&1
