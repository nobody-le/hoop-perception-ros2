"""YOLO detection + known-diameter 3D hoop localisation.

1-2 m: colour/depth helps initialise; the known rim diameter drives the
precision of the 3D centre.
3-5 m: depth is invalid, so the same known-diameter ellipse pose is used
without depth (source=YOLO_MONO).
"""

from __future__ import annotations

import math
import os
from typing import Optional

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from hoop_interfaces.msg import HoopTarget
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformListener

from .geometry import fit_ellipse_from_mask, pose_from_ellipse
from .yolo_detector import YoloOnnxDetector


def _quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ]
    )


class HoopYoloNode(Node):
    def __init__(self) -> None:
        super().__init__("hoop_yolo_node")

        self.declare_parameter("model_path", "")
        self.declare_parameter("color_topic", "/astra_s/color/image_raw")
        self.declare_parameter("color_info_topic", "/astra_s/color/camera_info")
        self.declare_parameter("depth_topic", "/astra_s/depth/image_raw")
        self.declare_parameter("depth_info_topic", "/astra_s/depth/camera_info")
        self.declare_parameter("output_topic", "/perception/hoop_target")
        self.declare_parameter("target_frame", "base_link")
        self.declare_parameter("diameter_m", 0.45)
        self.declare_parameter("conf_threshold", 0.25)
        self.declare_parameter("iou_threshold", 0.45)
        self.declare_parameter("input_size", 640)
        self.declare_parameter("rotations", 4)
        self.declare_parameter("tta_min_votes", 1)
        self.declare_parameter("bbox_margin", 0.10)
        self.declare_parameter("min_depth_m", 0.15)
        self.declare_parameter("max_depth_m", 2.5)
        self.declare_parameter("tf_timeout_sec", 0.3)
        self.declare_parameter("tf_use_latest_on_failure", True)
        self.declare_parameter("orange_h_min", 5)
        self.declare_parameter("orange_h_max", 30)
        self.declare_parameter("orange_s_min", 70)
        self.declare_parameter("orange_v_min", 40)

        self.model_path = self.get_parameter("model_path").value
        self.color_topic = self.get_parameter("color_topic").value
        self.color_info_topic = self.get_parameter("color_info_topic").value
        self.depth_topic = self.get_parameter("depth_topic").value
        self.depth_info_topic = self.get_parameter("depth_info_topic").value
        self.output_topic = self.get_parameter("output_topic").value
        self.target_frame = self.get_parameter("target_frame").value
        self.diameter_m = float(self.get_parameter("diameter_m").value)
        self.bbox_margin = float(self.get_parameter("bbox_margin").value)
        self.min_depth_m = float(self.get_parameter("min_depth_m").value)
        self.max_depth_m = float(self.get_parameter("max_depth_m").value)
        self.tf_timeout = float(self.get_parameter("tf_timeout_sec").value)
        self.tf_use_latest = bool(self.get_parameter("tf_use_latest_on_failure").value)
        self.orange_lo = np.array(
            [
                int(self.get_parameter("orange_h_min").value),
                int(self.get_parameter("orange_s_min").value),
                int(self.get_parameter("orange_v_min").value),
            ]
        )
        self.orange_hi = np.array(
            [
                int(self.get_parameter("orange_h_max").value),
                255,
                255,
            ]
        )

        self.bridge = CvBridge()
        self.color_info: Optional[CameraInfo] = None
        self.depth: Optional[np.ndarray] = None
        self.depth_stamp = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.detector = None
        try:
            self.detector = YoloOnnxDetector(
                self.model_path,
                input_size=int(self.get_parameter("input_size").value),
                conf_threshold=float(self.get_parameter("conf_threshold").value),
                iou_threshold=float(self.get_parameter("iou_threshold").value),
                class_names=["hoop"],
                rotations=int(self.get_parameter("rotations").value),
                tta_min_votes=int(self.get_parameter("tta_min_votes").value),
            )
            self.get_logger().info(
                f"loaded YOLO model: {self.model_path} "
                f"(rotations={self.get_parameter('rotations').value})"
            )
        except Exception as exc:
            self.get_logger().error(f"YOLO model not loaded: {exc}")

        self.pub = self.create_publisher(HoopTarget, self.output_topic, 10)
        self.create_subscription(
            Image, self.color_topic, self.color_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            CameraInfo, self.color_info_topic, self.color_info_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            Image, self.depth_topic, self.depth_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            CameraInfo, self.depth_info_topic, self.depth_info_cb, qos_profile_sensor_data
        )
        self.get_logger().info(
            f"color={self.color_topic} depth={self.depth_topic} "
            f"target={self.target_frame} D={self.diameter_m} m"
        )

    def color_info_cb(self, msg: CameraInfo) -> None:
        self.color_info = msg

    def depth_info_cb(self, msg: CameraInfo) -> None:
        pass

    def depth_cb(self, msg: Image) -> None:
        try:
            arr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            if msg.encoding in ("16UC1", "mono16"):
                self.depth = np.asarray(arr, dtype=np.float32) / 1000.0
            elif msg.encoding == "32FC1":
                self.depth = np.asarray(arr, dtype=np.float32)
            else:
                self.depth = None
                return
            self.depth_stamp = msg.header.stamp
        except Exception as exc:
            self.get_logger().warn(f"depth conversion failed: {exc}", throttle_duration_sec=2.0)

    def _depth_at(self, u: float, v: float) -> Optional[float]:
        if self.depth is None:
            return None
        h, w = self.depth.shape[:2]
        x = int(round(u))
        y = int(round(v))
        r = 8
        x0, x1 = max(0, x - r), min(w, x + r + 1)
        y0, y1 = max(0, y - r), min(h, y + r + 1)
        roi = self.depth[y0:y1, x0:x1]
        valid = roi[np.isfinite(roi) & (roi > self.min_depth_m) & (roi < self.max_depth_m)]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    def _find_ellipse(self, image: np.ndarray, bbox: dict):
        h, w = image.shape[:2]
        mx = (bbox["x2"] - bbox["x1"]) * self.bbox_margin
        my = (bbox["y2"] - bbox["y1"]) * self.bbox_margin
        x1 = int(max(0, math.floor(bbox["x1"] - mx)))
        y1 = int(max(0, math.floor(bbox["y1"] - my)))
        x2 = int(min(w - 1, math.ceil(bbox["x2"] + mx)))
        y2 = int(min(h - 1, math.ceil(bbox["y2"] + my)))
        if x2 <= x1 + 5 or y2 <= y1 + 5:
            return None
        crop = image[y1:y2, x1:x2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.orange_lo, self.orange_hi)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        ellipse = self._ellipse_from_mask(mask)
        if ellipse is None:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.medianBlur(gray, 5)
            edges = cv2.Canny(gray, 50, 150)
            edges = cv2.dilate(edges, kernel, iterations=1)
            ellipse = self._ellipse_from_mask(edges)
        if ellipse is None:
            return None
        (cx, cy), axes, angle = ellipse
        return ((cx + x1, cy + y1), axes, angle)

    @staticmethod
    def _ellipse_from_mask(mask: np.ndarray):
        contours, hierarchy = cv2.findContours(
            mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
        )
        if not contours:
            return None
        candidates = []
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < 80.0 or len(contour) < 5:
                continue
            # Prefer the inner hole of the rim torus.
            is_hole = hierarchy is not None and hierarchy[0][i][3] != -1
            candidates.append((is_hole, area, contour))
        if not candidates:
            return None
        candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
        for _, _, contour in candidates:
            try:
                ellipse = cv2.fitEllipse(contour)
            except cv2.error:
                continue
            (_, _), (ma, mb), _ = ellipse
            if min(ma, mb) < 15.0:
                continue
            if max(ma, mb) > 2.5 * math.hypot(mask.shape[1], mask.shape[0]):
                continue
            return ellipse
        return None

    def _lookup_tf(self, source_frame: str, stamp):
        try:
            return self.tf_buffer.lookup_transform(
                self.target_frame,
                source_frame,
                stamp,
                timeout=Duration(seconds=self.tf_timeout),
            )
        except Exception as exc:
            if not self.tf_use_latest:
                raise
            self.get_logger().warn(
                f"tf at stamp failed, using latest: {exc}", throttle_duration_sec=10.0
            )
            return self.tf_buffer.lookup_transform(
                self.target_frame, source_frame, Time()
            )

    def _transform_center_normal(self, center, normal, frame_id, stamp):
        tf = self._lookup_tf(frame_id, stamp)
        p0 = PointStamped()
        p0.header.stamp = stamp
        p0.header.frame_id = frame_id
        p0.point.x, p0.point.y, p0.point.z = map(float, center)
        p1 = PointStamped()
        p1.header.stamp = stamp
        p1.header.frame_id = frame_id
        p1.point.x = float(center[0] + 0.1 * normal[0])
        p1.point.y = float(center[1] + 0.1 * normal[1])
        p1.point.z = float(center[2] + 0.1 * normal[2])
        q0 = do_transform_point(p0, tf)
        q1 = do_transform_point(p1, tf)
        c = np.array([q0.point.x, q0.point.y, q0.point.z], dtype=np.float64)
        n = np.array(
            [q1.point.x - q0.point.x, q1.point.y - q0.point.y, q1.point.z - q0.point.z],
            dtype=np.float64,
        )
        norm = float(np.linalg.norm(n))
        if norm > 1e-9:
            n = n / norm
        R = _quat_to_matrix(tf.transform.rotation)
        return c, n, R

    def _publish(
        self,
        stamp,
        center,
        normal,
        covariance,
        confidence,
        status,
        source,
        debug="",
    ) -> None:
        msg = HoopTarget()
        msg.header.stamp = stamp
        msg.header.frame_id = self.target_frame
        msg.center.x = float(center[0])
        msg.center.y = float(center[1])
        msg.center.z = float(center[2])
        msg.normal.x = float(normal[0])
        msg.normal.y = float(normal[1])
        msg.normal.z = float(normal[2])
        cov = np.asarray(covariance, dtype=np.float64).reshape(3, 3)
        msg.covariance = [float(v) for v in cov.flatten()]
        msg.confidence = float(confidence)
        msg.status = int(status)
        msg.source = int(source)
        msg.debug = debug
        self.pub.publish(msg)

    def _publish_lost(self, stamp, status=HoopTarget.STATUS_LOST, debug="") -> None:
        nan = float("nan")
        self._publish(
            stamp,
            (nan, nan, nan),
            (nan, nan, nan),
            np.diag([nan, nan, nan]),
            0.0,
            status,
            HoopTarget.SOURCE_NONE,
            debug,
        )

    def color_cb(self, msg: Image) -> None:
        if self.color_info is None:
            self.get_logger().warn(
                "no color camera_info yet", throttle_duration_sec=2.0
            )
            return
        if self.detector is None:
            self._publish_lost(msg.header.stamp, HoopTarget.STATUS_INIT, "no model")
            return

        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().warn(f"color conversion failed: {exc}")
            return

        detections = self.detector.detect(image)
        if not detections:
            self._publish_lost(msg.header.stamp)
            return
        det = detections[0]
        K = np.asarray(self.color_info.k, dtype=np.float64).reshape(3, 3)
        ellipse = self._find_ellipse(image, det)
        if ellipse is None:
            # Fall back to the bbox centre + depth.
            u = 0.5 * (det["x1"] + det["x2"])
            v = 0.5 * (det["y1"] + det["y2"])
            z = self._depth_at(u, v)
            if z is None:
                self._publish_lost(msg.header.stamp, debug="no ellipse/depth")
                return
            fx, fy = K[0, 0], K[1, 1]
            cx, cy = K[0, 2], K[1, 2]
            center_cam = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])
            try:
                c, n, R = self._transform_center_normal(
                    center_cam, np.array([0.0, 0.0, -1.0]), msg.header.frame_id, msg.header.stamp
                )
            except Exception as exc:
                self._publish_lost(msg.header.stamp, HoopTarget.STATUS_INVALID, str(exc))
                return
            cov = np.diag([(0.02) ** 2, (0.02) ** 2, (0.03) ** 2])
            self._publish(
                msg.header.stamp, c, n, cov, 0.4 * det["score"],
                HoopTarget.STATUS_DEGRADED, HoopTarget.SOURCE_DEPTH_ONLY,
                "bbox+depth fallback",
            )
            return

        (ecx, ecy), _, _ = ellipse
        z_hint = self._depth_at(ecx, ecy)
        pose = pose_from_ellipse(
            ellipse, K, self.diameter_m, z_init=z_hint
        )
        if pose is None:
            self._publish_lost(msg.header.stamp, HoopTarget.STATUS_DEGRADED, "pose failed")
            return

        try:
            c, n, R = self._transform_center_normal(
                pose["center"], pose["normal"], msg.header.frame_id, msg.header.stamp
            )
        except Exception as exc:
            self._publish_lost(msg.header.stamp, HoopTarget.STATUS_INVALID, str(exc))
            return

        cov_cam = np.asarray(pose["covariance"], dtype=np.float64)
        cov = R @ cov_cam @ R.T

        # The known-diameter conic pose is the precision source.  Depth is a
        # sanity check, not a measurement to blend in: at 1 m the raw Astra S
        # bias was tens of mm, which would dominate a 10 mm target.
        depth_diff = None
        depth_ok = False
        if z_hint is not None:
            depth_diff = float(pose["center"][2] - z_hint)
            depth_ok = abs(depth_diff) < 0.15
        source = (
            HoopTarget.SOURCE_YOLO_DEPTH
            if depth_ok
            else HoopTarget.SOURCE_YOLO_MONO
        )
        status = HoopTarget.STATUS_TRACKING if depth_ok or z_hint is None else HoopTarget.STATUS_DEGRADED
        conf = float(det["score"]) * max(
            0.1, min(1.0, 1.0 - pose["reprojection_rms_px"] / 10.0)
        )
        if depth_diff is not None and not depth_ok:
            conf *= 0.6
        debug = (
            f"ellipse=({ecx:.1f},{ecy:.1f}) rms={pose['reprojection_rms_px']:.2f}px"
            + (f" depth_diff={depth_diff:+.3f}m" if depth_diff is not None else "")
        )
        self._publish(
            msg.header.stamp,
            c,
            n,
            cov,
            conf,
            status,
            source,
            debug,
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = HoopYoloNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
