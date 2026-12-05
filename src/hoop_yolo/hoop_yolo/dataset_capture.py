"""Save synchronized Astra S colour/depth frames for YOLO labelling.

Run while moving the camera/hoop through the scenes you care about.  The
output directory is CVAT-friendly:

  dataset/images/frame_<stamp>.jpg
  dataset/depth/frame_<stamp>.png
  dataset/meta.jsonl

Labels are added later (YOLO bbox or segmentation).
"""

from __future__ import annotations

import json
import os
from typing import Optional

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class DatasetCapture(Node):
    def __init__(self) -> None:
        super().__init__("hoop_dataset_capture")
        self.declare_parameter("output_dir", "~/hoop_dataset")
        self.declare_parameter("period_sec", 1.0)
        self.declare_parameter("enabled", True)
        self.declare_parameter("color_topic", "/astra_s/color/image_raw")
        self.declare_parameter("depth_topic", "/astra_s/depth/image_raw")

        self.output_dir = os.path.abspath(
            os.path.expanduser(self.get_parameter("output_dir").value)
        )
        self.period = float(self.get_parameter("period_sec").value)
        self.enabled = bool(self.get_parameter("enabled").value)
        self.color_topic = self.get_parameter("color_topic").value
        self.depth_topic = self.get_parameter("depth_topic").value

        os.makedirs(os.path.join(self.output_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "depth"), exist_ok=True)
        self.meta_path = os.path.join(self.output_dir, "meta.jsonl")
        self.meta_file = open(self.meta_path, "a", encoding="utf-8")

        self.bridge = CvBridge()
        self.color: Optional[np.ndarray] = None
        self.color_stamp = None
        self.depth: Optional[np.ndarray] = None
        self.depth_stamp = None
        self.last_saved_stamp = None
        self.count = 0

        self.create_subscription(
            Image, self.color_topic, self.color_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            Image, self.depth_topic, self.depth_cb, qos_profile_sensor_data
        )
        self.create_timer(self.period, self.tick)
        self.get_logger().info(f"saving to {self.output_dir} every {self.period}s")

    def color_cb(self, msg: Image) -> None:
        try:
            self.color = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            self.color_stamp = msg.header.stamp
        except Exception as exc:
            self.get_logger().warn(f"color conversion failed: {exc}")

    def depth_cb(self, msg: Image) -> None:
        try:
            arr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            if msg.encoding in ("16UC1", "mono16"):
                self.depth = np.asarray(arr, dtype=np.uint16)
            elif msg.encoding == "32FC1":
                m = np.asarray(arr, dtype=np.float32)
                self.depth = np.clip(m * 1000.0, 0, 65535).astype(np.uint16)
            else:
                self.depth = None
                return
            self.depth_stamp = msg.header.stamp
        except Exception as exc:
            self.get_logger().warn(f"depth conversion failed: {exc}")

    def tick(self) -> None:
        if not self.enabled or self.color is None or self.depth is None:
            return
        if self.color_stamp is None or self.depth_stamp is None:
            return
        ds = abs(
            (self.color_stamp.sec - self.depth_stamp.sec)
            + (self.color_stamp.nanosec - self.depth_stamp.nanosec) * 1e-9
        )
        if ds > 0.1:
            return
        stamp = f"{self.color_stamp.sec}_{self.color_stamp.nanosec:09d}"
        if stamp == self.last_saved_stamp:
            return
        self.count += 1
        name = f"frame_{stamp}"
        color_path = os.path.join(self.output_dir, "images", name + ".jpg")
        depth_path = os.path.join(self.output_dir, "depth", name + ".png")
        cv2.imwrite(color_path, self.color)
        cv2.imwrite(depth_path, self.depth)
        meta = {
            "image": os.path.join("images", name + ".jpg"),
            "depth": os.path.join("depth", name + ".png"),
            "stamp": {"sec": self.color_stamp.sec, "nanosec": self.color_stamp.nanosec},
            "color_frame": self.color_stamp,
        }
        self.meta_file.write(json.dumps(meta, default=str) + "\n")
        self.meta_file.flush()
        self.get_logger().info(f"saved {name} ({self.count})")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DatasetCapture()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.meta_file.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
