#!/usr/bin/env bash
# Quick bring-up check for the Astra S.
# Usage: bash astra_healthcheck.sh [depth_topic] [camera_info_topic]
set -uo pipefail

DEPTH_TOPIC="${1:-/astra_s/depth/image_raw}"
INFO_TOPIC="${2:-/astra_s/depth/camera_info}"

source /opt/ros/jazzy/setup.bash 2>/dev/null || true
source "$HOME/ros2_ws/install/setup.bash" 2>/dev/null || true

echo "== USB =="
lsusb | grep -i 2bc5 || echo "Astra S not visible; check usbipd or udev"

echo "== topics =="
ros2 topic list 2>/dev/null | grep -E 'astra_s|depth' || true

echo "== depth rate (10 s) =="
timeout 10 ros2 topic hz "$DEPTH_TOPIC" || echo "no depth messages"

echo "== camera_info frame =="
timeout 5 ros2 topic echo "$INFO_TOPIC" --once --field header.frame_id \
  || echo "no camera_info"

echo "== topic info =="
ros2 topic info "$DEPTH_TOPIC" -v 2>/dev/null || true

echo "== tf frames =="
ros2 run tf2_tools view_frames 2>/dev/null || true
