#!/usr/bin/env python3
"""v2 experiment: ellipse + known diameter + optional depth fusion.

Publishes on /perception/hoop_target_v2 and leaves the v1 demo untouched.

The rim is a dark thin ring, so the ellipse fit is gated: a contour ellipse
is accepted only when its centre, major axis and aspect are plausible.  If
not, the YOLO bbox is used as the ellipse.  The known inner diameter gives
the metric scale.  Astra S depth is sampled on the ellipse ring; it is
blended only when the depth sample is valid and consistent with the ellipse
pose.  The demo camera is static, so the latest base_link -> optical TF is
used; the image stamp stays on the message.
"""

import math
import random
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, Vector3Stamped
from hoop_interfaces.msg import HoopTarget
from hoop_yolo.yolo_detector import YoloOnnxDetector
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_geometry_msgs import do_transform_point, do_transform_vector3
from tf2_ros import Buffer, TransformListener

MODEL = os.environ.get("HOOP_MODEL", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "hoop.onnx"))
DIAMETER_M = 0.47
PRIOR_NORMAL = np.array([0.0, -1.0, 0.0], dtype=np.float64)  # optical up


def ellipse_points(ellipse, n=48):
    (cx, cy), (w, h), ang = ellipse
    a, b = w / 2.0, h / 2.0
    th = math.radians(ang)
    t = np.linspace(0.0, 2.0 * math.pi, int(n), endpoint=False)
    x = cx + a * np.cos(t) * math.cos(th) - b * np.sin(t) * math.sin(th)
    y = cy + a * np.cos(t) * math.sin(th) + b * np.sin(t) * math.cos(th)
    return np.column_stack((x, y))


def _finite(v):
    return v if math.isfinite(v) else None


class HoopTargetV2(Node):
    def __init__(self) -> None:
        super().__init__("hoop_target_v2")
        self.declare_parameter("color_topic", "/astra_s/color/image_raw")
        self.declare_parameter("info_topic", "/astra_s/color/camera_info")
        self.declare_parameter("depth_topic", "/astra_s/depth/image_raw")
        self.declare_parameter("output_topic", "/perception/hoop_target_v2")
        self.declare_parameter("target_frame", "base_link")
        self.declare_parameter("camera_frame", "astra_s_color_optical_frame")
        self.declare_parameter("diameter_m", DIAMETER_M)
        self.declare_parameter("conf_threshold", 0.25)
        self.declare_parameter("smooth_alpha", 0.35)
        self.declare_parameter("rim_depth_offset_m", 0.03)

        self.color_topic = self.get_parameter("color_topic").value
        self.info_topic = self.get_parameter("info_topic").value
        self.depth_topic = self.get_parameter("depth_topic").value
        self.output_topic = self.get_parameter("output_topic").value
        self.target_frame = self.get_parameter("target_frame").value
        self.camera_frame = self.get_parameter("camera_frame").value
        self.diameter = float(self.get_parameter("diameter_m").value)
        self.alpha = float(self.get_parameter("smooth_alpha").value)
        self.rim_offset = float(self.get_parameter("rim_depth_offset_m").value)
        rng = random.Random(7)
        self.ellipse_candidates = [
            (rng.uniform(-0.08, 0.08), rng.uniform(-0.06, 0.10),
             rng.uniform(0.92, 1.08), rng.uniform(0.18, 0.42), rng.uniform(-6, 6))
            for _ in range(600)
        ]
        self.last_ellipse = None
        self.last_ellipse_time = 0.0

        self.bridge = CvBridge()
        self.camera_info = None
        self.depth = None
        self.depth_stamp = None
        self.depth_aligned = False
        self.depth_med_cache = None
        self.depth_cache_time = 0.0
        self.depth_cache_n = 0
        self.last_center = None
        self.last_time = None

        self.detector = YoloOnnxDetector(
            MODEL, input_size=640,
            conf_threshold=float(self.get_parameter("conf_threshold").value),
            iou_threshold=0.45, class_names=["hoop"],
            rotations=1, tta_min_votes=1,
        )
        try:
            import onnxruntime as ort
            if "CUDAExecutionProvider" in ort.get_available_providers():
                self.detector.ort_session = ort.InferenceSession(
                    MODEL, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
                self.detector.ort_input = self.detector.ort_session.get_inputs()[0].name
                self.get_logger().info("v2 detector providers: CUDA")
            else:
                self.get_logger().info("v2 detector providers: CPU")
        except Exception as exc:
            self.get_logger().warn(f"v2 CUDA unavailable: {exc}")

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pub = self.create_publisher(HoopTarget, self.output_topic, 10)
        self.create_subscription(Image, self.color_topic, self.color_cb, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, self.info_topic, self.info_cb, qos_profile_sensor_data)
        self.create_subscription(Image, self.depth_topic, self.depth_cb, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, self.depth_topic.replace("/image_raw", "/camera_info"), self.depth_info_cb, qos_profile_sensor_data)
        self.get_logger().info(
            f"v2: {self.color_topic} + {self.depth_topic} -> {self.output_topic} "
            f"frame={self.target_frame} D={self.diameter} m")

    def info_cb(self, msg):
        self.camera_info = msg

    def depth_info_cb(self, msg):
        # With depth_registration=true the driver publishes the depth image
        # in astra_s_color_optical_frame, but its K can be NaN.  The image is
        # already aligned to colour, so colour K is the correct one.
        self.depth_aligned = (msg.header.frame_id == self.camera_frame)

    def depth_cb(self, msg):
        try:
            arr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            if msg.encoding not in ("16UC1", "mono16"):
                return
            self.depth = np.asarray(arr, dtype=np.float32) / 1000.0
            self.depth_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        except Exception:
            pass

    def _depth_at(self, u, v, r=2):
        if self.depth is None:
            return None
        h, w = self.depth.shape[:2]
        x, y = int(round(u)), int(round(v))
        roi = self.depth[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)]
        valid = roi[np.isfinite(roi) & (roi > 0.15) & (roi < 3.0)]
        return float(np.median(valid)) if valid.size else None

    def _ransac_ellipse(self, image, det):
        """Prior-guided RANSAC ellipse search.

        The rim is dark and thin, so a blind 5-point ellipse fit is dominated
        by the net.  Candidates are sampled around the YOLO bbox (centre,
        major, minor, small roll) and scored by horizontal-edge support on
        the rim band.  The best candidate is smoothed over time.
        """
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        bw, bh = x2 - x1, y2 - y1
        if bw < 20 or bh < 8:
            return None
        m = 0.20
        X1 = int(max(0, x1 - bw * m)); Y1 = int(max(0, y1 - bh * m))
        X2 = int(min(image.shape[1] - 1, x2 + bw * m)); Y2 = int(min(image.shape[0] - 1, y2 + bh * m))
        crop = image[Y1:Y2, X1:X2]
        if crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        edges = cv2.Canny(gray, 40, 120)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        hmask = np.zeros_like(edges)
        hmask[(edges > 0) & (np.abs(gy) > np.abs(gx))] = 255
        dt = cv2.distanceTransform(255 - hmask, cv2.DIST_L2, 3)
        bcx = 0.5 * (x1 + x2) - X1
        bcy = 0.5 * (y1 + y2) - Y1
        ylo = int(y1 + 0.05 * bh) - Y1
        yhi = int(y1 + 0.90 * bh) - Y1
        best = None
        best_score = -1e9
        for dx, dy, mf, nf, ang in self.ellipse_candidates:
            cx = bcx + dx * bw
            cy = bcy + dy * bh
            e = ((cx, cy), (mf * bw, nf * bh), ang)
            pts = ellipse_points(e, 48)
            xi = np.clip(pts[:, 0].astype(int), 0, edges.shape[1] - 1)
            yi = np.clip(pts[:, 1].astype(int), 0, edges.shape[0] - 1)
            dv = dt[yi, xi]
            inband = (yi >= ylo) & (yi <= yhi)
            if inband.sum() < 15:
                continue
            inl = int((dv[inband] < 2.0).sum())
            if inl < 20:
                continue
            angs = np.arctan2(pts[inband, 1] - bcy, pts[inband, 0] - bcx)
            cov = len(set((((angs + math.pi) / (2 * math.pi)) * 10).astype(int) % 10))
            score = inl + 2 * cov - 30 * abs(mf - 1.0) - 10 * math.hypot(dx * bw, dy * bh) / bw
            if score > best_score:
                best_score = score
                best = ((cx + X1, cy + Y1), (mf * bw, nf * bh), ang)
        if best is None:
            return None
        now = time.time()
        if self.last_ellipse is not None and now - self.last_ellipse_time < 0.5:
            (lcx, lcy), (lma, lmi), lang = self.last_ellipse
            (cx, cy), (ma, mi), ang = best
            best = ((0.4 * cx + 0.6 * lcx, 0.4 * cy + 0.6 * lcy),
                    (0.4 * ma + 0.6 * lma, 0.4 * mi + 0.6 * lmi),
                    0.4 * ang + 0.6 * lang)
        self.last_ellipse = best
        self.last_ellipse_time = now
        return best

    def _normal_from_ellipse(self, ellipse):
        (cx, cy), (w, h), _ = ellipse
        major, minor = max(w, h), min(w, h)
        if major < 1.0:
            return PRIOR_NORMAL.copy()
        ratio = max(0.02, min(0.999, minor / major))
        tilt = math.acos(ratio)
        pts = ellipse_points(ellipse, 48).astype(np.float64)
        pts -= pts.mean(axis=0, keepdims=True)
        cov = pts.T @ pts
        try:
            evals, evecs = np.linalg.eigh(cov)
            minor_dir = evecs[:, int(np.argmin(evals))]
        except np.linalg.LinAlgError:
            return PRIOR_NORMAL.copy()
        n = np.array([math.sin(tilt) * minor_dir[0],
                      math.sin(tilt) * minor_dir[1],
                      -math.cos(tilt)], dtype=np.float64)
        if np.dot(n, PRIOR_NORMAL) < 0:
            n = -n
        # A bbox ellipse is not a real contour; keep it close to the prior.
        if ratio < 0.30:
            n = 0.5 * n + 0.5 * PRIOR_NORMAL
        nn = np.linalg.norm(n)
        return n / nn if nn > 1e-9 else PRIOR_NORMAL.copy()

    def _lookup_tf(self):
        return self.tf_buffer.lookup_transform(
            self.target_frame, self.camera_frame, Time(),
            timeout=Duration(seconds=0.05))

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

    def _lost(self, stamp, status=HoopTarget.STATUS_LOST, debug=""):
        nan = float("nan")
        self._publish(stamp, (nan, nan, nan), (nan, nan, nan),
                      np.diag([nan, nan, nan]), 0.0, status,
                      HoopTarget.SOURCE_NONE, debug)

    def color_cb(self, msg):
        stamp = msg.header.stamp
        if self.camera_info is None:
            self._lost(stamp, HoopTarget.STATUS_INIT, "no camera_info")
            return
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self._lost(stamp, HoopTarget.STATUS_INVALID, f"image: {exc}")
            return
        dets = self.detector.detect(image)
        if not dets:
            self.last_center = None
            self._lost(stamp, HoopTarget.STATUS_LOST, "no detection")
            return
        det = max(dets, key=lambda d: d["score"])
        h, w = image.shape[:2]
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        bw, bh = x2 - x1, y2 - y1
        u, v = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        K = np.asarray(self.camera_info.k, dtype=np.float64).reshape(3, 3)
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        if bw < 20 or bw > 620:
            self._lost(stamp, HoopTarget.STATUS_DEGRADED, f"bbox width {bw:.0f}px")
            return

        ellipse = self._ransac_ellipse(image, det)
        if ellipse is None:
            ellipse = ((u, v), (bw, bh), 0.0)
            src = "bbox"
        else:
            src = "ransac"
        (ecx, ecy), (ew, eh), _ = ellipse
        major = max(ew, eh)
        z_pose = 0.5 * (fx + fy) * self.diameter / max(1.0, major)
        p_cam = np.array([(ecx - cx) * z_pose / fx,
                          (ecy - cy) * z_pose / fy,
                          z_pose], dtype=np.float64)
        if src == "bbox":
            n_cam = PRIOR_NORMAL.copy()
        else:
            n_cam = self._normal_from_ellipse(ellipse)
            if np.dot(n_cam, PRIOR_NORMAL) < 0:
                n_cam = -n_cam
            if np.dot(n_cam, PRIOR_NORMAL) < math.cos(math.radians(60.0)):
                n_cam = PRIOR_NORMAL.copy()

        # Depth on the ellipse ring: only valid samples are used.
        depth_med = None
        depth_n = 0
        depth_diff = None
        now_depth = stamp.sec + stamp.nanosec * 1e-9
        depth_fresh = (self.depth_stamp is not None and
                       abs(now_depth - self.depth_stamp) < 0.25)
        depth_cached = False
        if depth_fresh and self.depth_aligned:
            # The registered depth image is in colour optical frame.  The rim
            # itself is thin/dark, so use the valid backboard pixels around
            # the bbox as the hoop-plane depth constraint.
            mx, my = 0.30 * bw, 0.30 * bh
            X1 = int(max(0, x1 - mx)); Y1 = int(max(0, y1 - my))
            X2 = int(min(w, x2 + mx)); Y2 = int(min(h, y2 + my))
            roi = self.depth[Y1:Y2, X1:X2]
            vals = roi[np.isfinite(roi) & (roi > 0.15) & (roi < 3.0)]
            depth_n = int(vals.size)
            if depth_n >= 30:
                depth_med = float(np.median(vals))
                self.depth_med_cache = depth_med
                self.depth_cache_time = time.time()
                self.depth_cache_n = depth_n
        if depth_med is None and self.depth_med_cache is not None and time.time() - self.depth_cache_time < 0.50:
            depth_med = self.depth_med_cache
            depth_n = self.depth_cache_n
            depth_cached = True
        z_depth_center = None
        if depth_med is not None:
            z_depth_center = depth_med - self.rim_offset
            depth_diff = z_depth_center - z_pose
            if abs(depth_diff) < 0.20:
                z_pose = 0.30 * z_pose + 0.70 * z_depth_center
                p_cam = np.array([(ecx - cx) * z_pose / fx,
                                  (ecy - cy) * z_pose / fy,
                                  z_pose], dtype=np.float64)

        try:
            tf = self._lookup_tf()
        except Exception as exc:
            self._lost(stamp, HoopTarget.STATUS_INVALID, f"tf: {exc}")
            return
        ps = PointStamped(); ps.header.stamp = stamp; ps.header.frame_id = self.camera_frame
        ps.point.x, ps.point.y, ps.point.z = map(float, p_cam)
        q = do_transform_point(ps, tf)
        c = np.array([q.point.x, q.point.y, q.point.z])
        ns = Vector3Stamped(); ns.header.stamp = stamp; ns.header.frame_id = self.camera_frame
        ns.vector.x, ns.vector.y, ns.vector.z = map(float, n_cam)
        nv = do_transform_vector3(ns, tf).vector
        nn = math.sqrt(nv.x * nv.x + nv.y * nv.y + nv.z * nv.z)
        if nn > 1e-9:
            nv.x, nv.y, nv.z = nv.x / nn, nv.y / nn, nv.z / nn

        now = time.time()
        if self.last_center is not None and self.last_time is not None and now - self.last_time < 0.5:
            c = self.alpha * c + (1.0 - self.alpha) * self.last_center
        self.last_center = c.copy(); self.last_time = now

        margin = min(x1, y1, w - 1 - x2, h - 1 - y2)
        if margin <= 3 or z_pose < 0.4 or z_pose > 6.0 or det["score"] < 0.30:
            status = HoopTarget.STATUS_DEGRADED
        elif depth_med is not None and depth_diff is not None and abs(depth_diff) > 0.20:
            status = HoopTarget.STATUS_DEGRADED
        else:
            status = HoopTarget.STATUS_TRACKING

        source = (HoopTarget.SOURCE_YOLO_DEPTH if depth_med is not None and
                  depth_diff is not None and abs(depth_diff) <= 0.20
                  else HoopTarget.SOURCE_YOLO_MONO)
        conf = float(det["score"]) * (1.0 if src == "ransac" else 0.95)
        if depth_med is not None and depth_diff is not None and abs(depth_diff) <= 0.20:
            conf = min(1.0, conf + 0.05)
        sigma_x = 0.10 if depth_med is not None else 0.15
        cov = np.diag([sigma_x ** 2, 0.04 ** 2, 0.04 ** 2])
        if depth_med is None:
            depth_txt = "unaligned" if not self.depth_aligned else "invalid"
        else:
            depth_txt = (f"{'cached' if depth_cached else 'ok'} {depth_med:.2f}m"
                         f"->{z_depth_center:.2f} n={depth_n} diff={depth_diff:+.2f}")
        debug = (f"ellipse={src} axes={major:.0f}/{min(ew, eh):.0f} "
                 f"z_pose={z_pose:.2f}m depth={depth_txt} score={det['score']:.2f}")
        self._publish(stamp, c, (nv.x, nv.y, nv.z), cov, conf, status, source, debug)


def main(args=None):
    rclpy.init(args=args)
    node = HoopTargetV2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
