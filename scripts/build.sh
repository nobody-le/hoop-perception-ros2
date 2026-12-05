#!/usr/bin/env bash
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
source /opt/ros/${ROS_DISTRO:-jazzy}/setup.bash
cd "$REPO"
rosdep install --from-paths src --ignore-src -r -y || true
colcon build --symlink-install
