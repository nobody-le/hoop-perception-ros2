#!/usr/bin/env python3
"""Monocular 3D hoop target for the live demo.

The rim inner diameter is known (0.47 m), so the bbox width gives a metric
depth: z = fx * D / width_px.  The bbox centre is back-projected and
transformed from the colour optical frame to base_link.

base_link is defined at the camera mount for this demo: a static identity
transform base_link -> astra_s_link is published at startup.  Replace that
transform with the real robot extrinsic when the camera is mounted on the
robot.
"""

import math
import os
import time

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, TransformStamped, Vector3Stamped
from hoop_interfaces.msg import HoopTarget
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_geometry_msgs import do_transform_point, do_transform_vector3
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformListener

from hoop_yolo.yolo_detector import YoloOnnxDetector

MODEL = os.environ.get("HOOP_MODEL", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "hoop.onnx"))
DIAMETER_M = 0.47
STATUS_NAMES = {
    0: "INIT",
    1: "TRACKING",
    2: "DEGRADED",
    3: "LOST",
    4: "INVALID",
    5: "OUT_OF_FOV",
}


def _nan() -> float:
    return float("nan")


class HoopTargetDemo(Node):
    def __init__(self) -> None:
        super().__init__("hoop_target_demo")
        self.declare_parameter("color_topic", "/astra_s/color/image_raw")
        self.declare_parameter("info_topic", "/astra_s/color/camera_info")
        self.declare_parameter("output_topic", "/perception/hoop_target")
        self.declare_parameter("target_frame", "base_link")
        self.declare_parameter("camera_frame", "astra_s_color_optical_frame")
        self.declare_parameter("diameter_m", DIAMETER_M)
        self.declare_parameter("conf_threshold", 0.25)
        self.declare_parameter("smooth_alpha", 0.35)

        self.color_topic = self.get_parameter("color_topic").value
        self.info_topic = self.get_parameter("info_topic").value
        self.output_topic = self.get_parameter("output_topic").value
        self.target_frame = self.get_parameter("target_frame").value
        self.camera_frame = self.get_parameter("camera_frame").value
        self.diameter = float(self.get_parameter("diameter_m").value)
        self.alpha = float(self.get_parameter("smooth_alpha").value)

        self.bridge = CvBridge()
        self.camera_info = None
        self.last_center = None
        self.last_stamp = None
        self.detector = YoloOnnxDetector(
            MODEL,
            input_size=640,
            conf_threshold=float(self.get_parameter("conf_threshold").value),
            iou_threshold=0.45,
            class_names=["hoop"],
            rotations=1,
            tta_min_votes=1,
        )
        try:
            import onnxruntime as ort
            if "CUDAExecutionProvider" in ort.get_available_providers():
                self.detector.ort_session = ort.InferenceSession(
                    MODEL, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
                )
                self.detector.ort_input = self.detector.ort_session.get_inputs()[0].name
                self.get_logger().info("detector providers: CUDA")
            else:
                self.get_logger().info("detector providers: CPU")
        except Exception as exc:
            self.get_logger().warn(f"CUDA detector unavailable, using CPU: {exc}")

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_pub = StaticTransformBroadcaster(self)
        self._publish_base_tf()

        self.pub = self.create_publisher(HoopTarget, self.output_topic, 10)
        self.create_subscription(
            Image, self.color_topic, self.color_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            CameraInfo, self.info_topic, self.info_cb, qos_profile_sensor_data
        )
        self.get_logger().info(
            f"hoop demo: {self.color_topic} -> {self.output_topic} "
            f"frame={self.target_frame} D={self.diameter} m"
        )

    def _publish_base_tf(self):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "base_link"
        t.child_frame_id = "astra_s_link"
        t.transform.rotation.w = 1.0
        self.tf_pub.sendTransform(t)

    def info_cb(self, msg: CameraInfo):
        self.camera_info = msg

    def _lookup_tf(self, stamp):
        # The demo camera is statically mounted.  Looking up the exact image
        # stamp often waits for the 10 Hz camera TF; use the latest transform
        # and keep the image stamp on the message itself.
        return self.tf_buffer.lookup_transform(
            self.target_frame,
            self.camera_frame,
            Time(),
            timeout=Duration(seconds=0.05),
        )

    def _publish(self, stamp, center, normal, cov, conf, status, source, debug):
        m = HoopTarget()
        m.header.stamp = stamp
        m.header.frame_id = self.target_frame
        m.center.x, m.center.y, m.center.z = map(float, center)
        m.normal.x, m.normal.y, m.normal.z = map(float, normal)
        m.covariance = [float(v) for v in np.asarray(cov).reshape(-1)]
        m.confidence = float(conf)
        m.status = int(status)
        m.source = int(source)
        m.debug = debug
        self.pub.publish(m)

    def _publish_lost(self, stamp, status=HoopTarget.STATUS_LOST, debug=""):
        self._publish(
            stamp,
            (_nan(), _nan(), _nan()),
            (_nan(), _nan(), _nan()),
            np.diag([_nan(), _nan(), _nan()]),
            0.0,
            status,
            HoopTarget.SOURCE_NONE,
            debug,
        )

    def color_cb(self, msg: Image):
        stamp = msg.header.stamp
        if self.camera_info is None:
            self._publish_lost(stamp, HoopTarget.STATUS_INIT, "no camera_info")
            return
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self._publish_lost(stamp, HoopTarget.STATUS_INVALID, f"image: {exc}")
            return

        dets = self.detector.detect(image)
        if not dets:
            self.last_center = None
            self.last_stamp = None
            self._publish_lost(stamp, HoopTarget.STATUS_LOST, "no detection")
            return

        det = max(dets, key=lambda d: d["score"])
        h, w = image.shape[:2]
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        bw, bh = x2 - x1, y2 - y1
        u, v = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        K = np.asarray(self.camera_info.k, dtype=np.float64).reshape(3, 3)
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        if bw < 20.0 or bw > 620.0:
            self._publish_lost(stamp, HoopTarget.STATUS_DEGRADED, f"bbox width {bw:.0f}px")
            return

        z = fx * self.diameter / bw
        p_cam = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=np.float64)

        # Rim plane normal: optical +Y is down, so -Y is up.
        n_cam = np.array([0.0, -1.0, 0.0])

        try:
            tf = self._lookup_tf(stamp)
        except Exception as exc:
            self._publish_lost(stamp, HoopTarget.STATUS_INVALID, f"tf: {exc}")
            return

        ps = PointStamped()
        ps.header.stamp = stamp
        ps.header.frame_id = self.camera_frame
        ps.point.x, ps.point.y, ps.point.z = map(float, p_cam)
        center = do_transform_point(ps, tf)
        c = np.array([center.point.x, center.point.y, center.point.z])

        ns = Vector3Stamped()
        ns.header.stamp = stamp
        ns.header.frame_id = self.camera_frame
        ns.vector.x, ns.vector.y, ns.vector.z = map(float, n_cam)
        n = do_transform_vector3(ns, tf).vector
        nn = math.sqrt(n.x * n.x + n.y * n.y + n.z * n.z)
        if nn > 1e-9:
            n.x, n.y, n.z = n.x / nn, n.y / nn, n.z / nn

        # Light temporal smoothing; reset if the gap is large.
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.last_center is not None and self.last_stamp is not None and now - self.last_stamp < 0.5:
            c = self.alpha * c + (1.0 - self.alpha) * self.last_center
        self.last_center = c.copy()
        self.last_stamp = now

        margin = min(x1, y1, w - 1 - x2, h - 1 - y2)
        if margin <= 3.0:
            status = HoopTarget.STATUS_DEGRADED
        elif z < 0.4 or z > 6.0 or det["score"] < 0.30:
            status = HoopTarget.STATUS_DEGRADED
        else:
            status = HoopTarget.STATUS_TRACKING

        cov = np.diag([0.12 ** 2, 0.04 ** 2, 0.04 ** 2])
        conf = float(det["score"])
        debug = f"mono bbox {bw:.0f}x{bh:.0f}px z={z:.2f}m score={det['score']:.2f}"
        self._publish(
            stamp, c, (n.x, n.y, n.z), cov, conf, status,
            HoopTarget.SOURCE_YOLO_MONO, debug,
        )


def main(args=None):
    rclpy.init(args=args)
    node = HoopTargetDemo()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
