#!/usr/bin/env bash
# One-time host setup for the Orbbec Astra S USB stack and calibration tools.
# Run with sudo:
#   sudo bash ~/ros2_ws/src/hoop_depth_tools/scripts/setup_host.sh
set -euo pipefail

if [[ ${EUID} -ne 0 ]]; then
  echo "Please run with sudo: sudo bash $0"
  exit 1
fi

REAL_USER="${SUDO_USER:-$USER}"
USER_HOME="$(getent passwd "$REAL_USER" | cut -d: -f6)"
REPO="${REPO:-$USER_HOME/ros2_ws/src/ros2_astra_camera}"

echo "== installing build and calibration dependencies =="
apt-get update
apt-get install -y \
  libgflags-dev \
  libgoogle-glog-dev \
  libuvc-dev \
  ros-jazzy-image-publisher \
  ros-jazzy-camera-calibration

echo "== installing Orbbec USB udev rules =="
RULES="$REPO/astra_camera/scripts/56-orbbec-usb.rules"
if [[ ! -f "$RULES" ]]; then
  echo "ERROR: udev rules not found at $RULES"
  echo "Clone https://github.com/orbbec/ros2_astra_camera first."
  exit 1
fi
install -m 0644 "$RULES" /etc/udev/rules.d/56-orbbec-usb.rules
udevadm control --reload-rules
udevadm trigger

echo "== adding $REAL_USER to dialout (for the IMU serial port) =="
usermod -aG dialout "$REAL_USER" || true

echo
echo "Done. Re-login (or reboot WSL) before using the serial IMU."
echo "Re-plug / re-attach the Astra S, then run: lsusb | grep 2bc5"
