"""Measure a depth ROI and publish the 3D point in a target frame.

The node keeps the latest ROI (or pixel) and probes every incoming depth
frame. It is intended as the first end-to-end check of driver, intrinsics,
tf, units, and timestamps.
"""

from __future__ import annotations

import math

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, RegionOfInterest
from std_msgs.msg import Bool
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformListener

from .geometry import backproject_roi, depth_stats, depth_to_meters, resolve_roi


class DepthProbe(Node):
    def __init__(self) -> None:
        super().__init__("depth_probe")

        self.declare_parameter("depth_topic", "/astra_s/depth/image_raw")
        self.declare_parameter("camera_info_topic", "/astra_s/depth/camera_info")
        self.declare_parameter("roi_topic", "/depth_probe/roi")
        self.declare_parameter("pixel_topic", "/depth_probe/pixel")
        self.declare_parameter("point_topic", "/depth_probe/point")
        self.declare_parameter("valid_topic", "/depth_probe/valid")
        self.declare_parameter("target_frame", "base_link")
        self.declare_parameter("min_depth_m", 0.05)
        self.declare_parameter("max_depth_m", 5.0)
        self.declare_parameter("default_roi_size", 21)
        self.declare_parameter("pixel_radius", 5)
        self.declare_parameter("tf_timeout_sec", 0.1)
        self.declare_parameter("tf_use_latest_on_failure", True)
        self.declare_parameter("log_period_sec", 2.0)

        self.depth_topic = self.get_parameter("depth_topic").value
        self.camera_info_topic = self.get_parameter("camera_info_topic").value
        self.roi_topic = self.get_parameter("roi_topic").value
        self.pixel_topic = self.get_parameter("pixel_topic").value
        self.point_topic = self.get_parameter("point_topic").value
        self.valid_topic = self.get_parameter("valid_topic").value
        self.target_frame = self.get_parameter("target_frame").value
        self.min_depth_m = float(self.get_parameter("min_depth_m").value)
        self.max_depth_m = float(self.get_parameter("max_depth_m").value)
        self.default_roi_size = int(self.get_parameter("default_roi_size").value)
        self.pixel_radius = int(self.get_parameter("pixel_radius").value)
        self.tf_timeout = float(self.get_parameter("tf_timeout_sec").value)
        self.tf_use_latest = bool(
            self.get_parameter("tf_use_latest_on_failure").value
        )
        self.log_period = float(self.get_parameter("log_period_sec").value)

        self.bridge = CvBridge()
        self.camera_info: CameraInfo | None = None
        self.roi: RegionOfInterest | None = None
        self._last_log_ns = 0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.point_pub = self.create_publisher(PointStamped, self.point_topic, 10)
        self.valid_pub = self.create_publisher(Bool, self.valid_topic, 10)

        self.create_subscription(
            Image, self.depth_topic, self.depth_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            CameraInfo,
            self.camera_info_topic,
            self.info_cb,
            qos_profile_sensor_data,
        )
        self.create_subscription(RegionOfInterest, self.roi_topic, self.roi_cb, 10)
        self.create_subscription(PointStamped, self.pixel_topic, self.pixel_cb, 10)

        self.get_logger().info(
            f"depth={self.depth_topic} info={self.camera_info_topic} "
            f"target={self.target_frame}"
        )

    def info_cb(self, msg: CameraInfo) -> None:
        self.camera_info = msg

    def roi_cb(self, msg: RegionOfInterest) -> None:
        self.roi = msg
        self.get_logger().info(
            f"ROI set: x={msg.x_offset} y={msg.y_offset} "
            f"w={msg.width} h={msg.height}"
        )

    def pixel_cb(self, msg: PointStamped) -> None:
        u = int(round(msg.point.x))
        v = int(round(msg.point.y))
        r = max(0, self.pixel_radius)
        self.roi = RegionOfInterest(
            x_offset=max(0, u - r),
            y_offset=max(0, v - r),
            width=2 * r + 1,
            height=2 * r + 1,
        )
        self.get_logger().info(f"pixel set: u={u} v={v} radius={r}")

    def _default_roi(self, width: int, height: int) -> RegionOfInterest:
        size = max(1, self.default_roi_size)
        cx, cy = width // 2, height // 2
        half = size // 2
        x = max(0, min(cx - half, width - 1))
        y = max(0, min(cy - half, height - 1))
        return RegionOfInterest(
            x_offset=x,
            y_offset=y,
            width=max(1, min(size, width - x)),
            height=max(1, min(size, height - y)),
        )

    def _publish_invalid(self, stamp) -> None:
        msg = PointStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = self.target_frame
        msg.point.x = math.nan
        msg.point.y = math.nan
        msg.point.z = math.nan
        self.point_pub.publish(msg)
        self.valid_pub.publish(Bool(data=False))

    def depth_cb(self, msg: Image) -> None:
        if self.camera_info is None:
            self.get_logger().warn(
                "no camera_info yet; cannot probe", throttle_duration_sec=2.0
            )
            return

        K = np.asarray(self.camera_info.k, dtype=np.float64)
        if K.size != 9:
            self.get_logger().error("camera_info.k is not 9 elements")
            return

        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        if depth.ndim != 2:
            self.get_logger().error(f"depth image is not 2D: shape={depth.shape}")
            return

        height, width = depth.shape[:2]
        roi = self.roi if self.roi is not None else self._default_roi(width, height)
        bounds = resolve_roi(roi, width, height)

        try:
            depth_m = depth_to_meters(depth, msg.encoding)
        except ValueError as exc:
            self.get_logger().error(str(exc))
            return

        stats = depth_stats(depth_m, bounds, self.min_depth_m, self.max_depth_m)
        try:
            points = backproject_roi(
                depth_m,
                K,
                bounds,
                self.min_depth_m,
                self.max_depth_m,
                stride=1,
            )
        except ValueError as exc:
            self._publish_invalid(msg.header.stamp)
            self.get_logger().error(str(exc))
            return
        if stats is None or points.shape[0] == 0:
            self._publish_invalid(msg.header.stamp)
            self.get_logger().warn(
                "no valid depth in ROI",
                throttle_duration_sec=2.0,
            )
            return

        # Component-wise median is robust against holes and mixed edges.
        xyz = np.median(points, axis=0)
        point = PointStamped()
        point.header.stamp = msg.header.stamp
        point.header.frame_id = msg.header.frame_id
        point.point.x = float(xyz[0])
        point.point.y = float(xyz[1])
        point.point.z = float(xyz[2])

        if self.target_frame != msg.header.frame_id:
            transform = None
            try:
                transform = self.tf_buffer.lookup_transform(
                    self.target_frame,
                    msg.header.frame_id,
                    msg.header.stamp,
                    timeout=Duration(seconds=self.tf_timeout),
                )
            except Exception as exc:
                if self.tf_use_latest:
                    try:
                        transform = self.tf_buffer.lookup_transform(
                            self.target_frame,
                            msg.header.frame_id,
                            Time(),
                        )
                        self.get_logger().warn(
                            f"tf at stamp failed; using latest transform: {exc}",
                            throttle_duration_sec=10.0,
                        )
                    except Exception as latest_exc:
                        self.get_logger().warn(
                            f"tf fallback failed: {latest_exc}",
                            throttle_duration_sec=2.0,
                        )
                else:
                    self.get_logger().warn(
                        f"tf {msg.header.frame_id} -> {self.target_frame} failed: {exc}",
                        throttle_duration_sec=2.0,
                    )
            if transform is None:
                self._publish_invalid(msg.header.stamp)
                return
            point = do_transform_point(point, transform)

        point.header.frame_id = self.target_frame
        self.point_pub.publish(point)
        self.valid_pub.publish(Bool(data=True))

        now_ns = self.get_clock().now().nanoseconds
        if now_ns - self._last_log_ns >= int(self.log_period * 1e9):
            self._last_log_ns = now_ns
            self.get_logger().info(
                "probe: "
                f"median={stats['median_m']:.4f} m "
                f"valid={stats['valid_ratio']:.2f} "
                f"base=[{point.point.x:.4f}, {point.point.y:.4f}, "
                f"{point.point.z:.4f}]"
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DepthProbe()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
