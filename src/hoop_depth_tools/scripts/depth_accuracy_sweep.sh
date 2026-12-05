#!/usr/bin/env bash
# Run one depth_quality capture at a measured target distance.
# Usage: bash depth_accuracy_sweep.sh 1.0 [roi_x roi_y roi_w roi_h]
set -euo pipefail

DIST="${1:?usage: $0 <distance_m> [roi_x roi_y roi_w roi_h]}"
ROI_X="${2:-220}"
ROI_Y="${3:-140}"
ROI_W="${4:-200}"
ROI_H="${5:-200}"
OUT="${OUT:-/tmp/dq_${DIST}m.csv}"

source /opt/ros/jazzy/setup.bash 2>/dev/null || true
source "$HOME/ros2_ws/install/setup.bash" 2>/dev/null || true

echo "distance=${DIST} m roi=(${ROI_X},${ROI_Y},${ROI_W},${ROI_H}) out=${OUT}"
ros2 run hoop_depth_tools depth_quality --ros-args \
  -p frames:=30 \
  -p roi_x:="${ROI_X}" \
  -p roi_y:="${ROI_Y}" \
  -p roi_width:="${ROI_W}" \
  -p roi_height:="${ROI_H}" \
  -p output_csv:="${OUT}"

echo "csv=${OUT}"
echo "json=${OUT}.json"
