"""Collect depth-plane statistics over a fixed ROI and write a CSV.

Typical use: put a flat board at 0.5, 1.0, 1.5 or 2.0 m in front of the
Astra S, run this node for 30 frames, and compare median depth / plane RMS
against a tape measure.
"""

from __future__ import annotations

import csv
import json
import math
import os
from typing import Optional

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, RegionOfInterest

from .geometry import (
    backproject_roi,
    depth_stats,
    depth_to_meters,
    fit_plane,
    normal_angle_deg,
    resolve_roi,
)

CSV_FIELDS = [
    "frame",
    "stamp_sec",
    "valid_ratio",
    "median_m",
    "mean_m",
    "std_m",
    "plane_rms_m",
    "normal_angle_deg",
    "num_points",
]


class DepthQuality(Node):
    def __init__(self) -> None:
        super().__init__("depth_quality")

        self.declare_parameter("depth_topic", "/astra_s/depth/image_raw")
        self.declare_parameter("camera_info_topic", "/astra_s/depth/camera_info")
        self.declare_parameter("roi_x", 220)
        self.declare_parameter("roi_y", 140)
        self.declare_parameter("roi_width", 200)
        self.declare_parameter("roi_height", 200)
        self.declare_parameter("frames", 30)
        self.declare_parameter("stride", 2)
        self.declare_parameter("min_depth_m", 0.1)
        self.declare_parameter("max_depth_m", 2.5)
        self.declare_parameter("output_csv", "depth_quality.csv")

        self.depth_topic = self.get_parameter("depth_topic").value
        self.camera_info_topic = self.get_parameter("camera_info_topic").value
        self.roi = RegionOfInterest(
            x_offset=int(self.get_parameter("roi_x").value),
            y_offset=int(self.get_parameter("roi_y").value),
            width=int(self.get_parameter("roi_width").value),
            height=int(self.get_parameter("roi_height").value),
        )
        self.target_frames = max(1, int(self.get_parameter("frames").value))
        self.stride = max(1, int(self.get_parameter("stride").value))
        self.min_depth_m = float(self.get_parameter("min_depth_m").value)
        self.max_depth_m = float(self.get_parameter("max_depth_m").value)
        self.output_csv = str(self.get_parameter("output_csv").value)

        self.bridge = CvBridge()
        self.camera_info: Optional[CameraInfo] = None
        self.rows: list[dict] = []
        self.done = False
        self._written = False

        self.create_subscription(
            Image, self.depth_topic, self.depth_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            CameraInfo,
            self.camera_info_topic,
            self.info_cb,
            qos_profile_sensor_data,
        )

        self.get_logger().info(
            f"depth={self.depth_topic} frames={self.target_frames} "
            f"roi=({self.roi.x_offset},{self.roi.y_offset},"
            f"{self.roi.width},{self.roi.height}) csv={self.output_csv or 'off'}"
        )

    def info_cb(self, msg: CameraInfo) -> None:
        self.camera_info = msg

    def depth_cb(self, msg: Image) -> None:
        if self.done or self.camera_info is None:
            return

        K = np.asarray(self.camera_info.k, dtype=np.float64)
        if K.size != 9:
            self.get_logger().error("camera_info.k is not 9 elements")
            return

        try:
            depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            depth_m = depth_to_meters(depth, msg.encoding)
        except Exception as exc:
            self.get_logger().error(f"depth conversion failed: {exc}")
            return

        if depth_m.ndim != 2:
            self.get_logger().error(f"depth image is not 2D: {depth_m.shape}")
            return

        height, width = depth_m.shape[:2]
        bounds = resolve_roi(self.roi, width, height)
        stats = depth_stats(depth_m, bounds, self.min_depth_m, self.max_depth_m)

        try:
            points = backproject_roi(
                depth_m,
                K,
                bounds,
                self.min_depth_m,
                self.max_depth_m,
                stride=self.stride,
            )
        except ValueError as exc:
            self.get_logger().error(str(exc))
            return
        plane = fit_plane(points)
        angle = normal_angle_deg(plane["normal"]) if plane else math.nan

        row = {
            "frame": len(self.rows) + 1,
            "stamp_sec": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            "valid_ratio": stats["valid_ratio"] if stats else 0.0,
            "median_m": stats["median_m"] if stats else math.nan,
            "mean_m": stats["mean_m"] if stats else math.nan,
            "std_m": stats["std_m"] if stats else math.nan,
            "plane_rms_m": plane["rms_m"] if plane else math.nan,
            "normal_angle_deg": angle,
            "num_points": plane["num_points"] if plane else 0,
        }
        self.rows.append(row)

        if len(self.rows) >= self.target_frames:
            self._finish()

    def _finish(self) -> None:
        if self._written:
            return
        self._written = True
        self._write_csv()
        self._log_summary()
        self.done = True

    def _write_csv(self) -> None:
        if not self.output_csv or not self.rows:
            return
        path = os.path.abspath(os.path.expanduser(self.output_csv))
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
        self.get_logger().info(f"wrote {len(self.rows)} rows to {path}")

    def _log_summary(self) -> None:
        if not self.rows:
            return
        med = np.array([r["median_m"] for r in self.rows], dtype=np.float64)
        rms = np.array([r["plane_rms_m"] for r in self.rows], dtype=np.float64)
        inv = np.array([r["valid_ratio"] for r in self.rows], dtype=np.float64)
        summary = {
            "frames": len(self.rows),
            "median_m_mean": float(np.nanmean(med)) if np.any(np.isfinite(med)) else None,
            "median_m_std": float(np.nanstd(med)) if np.any(np.isfinite(med)) else None,
            "plane_rms_m_mean": float(np.nanmean(rms)) if np.any(np.isfinite(rms)) else None,
            "valid_ratio_mean": float(np.mean(inv)),
        }
        self.get_logger().info("summary " + json.dumps(summary, ensure_ascii=False))
        if self.output_csv:
            path = os.path.abspath(os.path.expanduser(self.output_csv)) + ".json"
            with open(path, "w") as f:
                json.dump(summary, f, indent=2)
            self.get_logger().info(f"wrote summary to {path}")

    def finalize(self) -> None:
        self._finish()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DepthQuality()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.finalize()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
