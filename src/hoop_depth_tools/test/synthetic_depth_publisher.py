"""Publish a synthetic 1 m plane for offline depth_probe tests."""

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image


class SyntheticDepth(Node):
    def __init__(self) -> None:
        super().__init__("synthetic_depth")
        self.width = 640
        self.height = 480
        self.declare_parameter("depth_m", 1.0)
        self.depth_m = float(self.get_parameter("depth_m").value)
        self.depth_mm = int(round(self.depth_m * 1000.0))

        self.info = CameraInfo()
        self.info.header.frame_id = "camera_depth_optical_frame"
        self.info.width = self.width
        self.info.height = self.height
        self.info.k = [500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0]
        self.info.p = [
            500.0,
            0.0,
            320.0,
            0.0,
            0.0,
            500.0,
            240.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
        ]

        self.pub_img = self.create_publisher(
            Image, "/astra_s/depth/image_raw", qos_profile_sensor_data
        )
        self.pub_info = self.create_publisher(
            CameraInfo, "/astra_s/depth/camera_info", qos_profile_sensor_data
        )
        self.timer = self.create_timer(1.0 / 30.0, self.tick)

    def tick(self) -> None:
        now = self.get_clock().now().to_msg()
        self.info.header.stamp = now

        img = Image()
        img.header.stamp = now
        img.header.frame_id = "camera_depth_optical_frame"
        img.height = self.height
        img.width = self.width
        img.encoding = "16UC1"
        img.is_bigendian = 0
        img.step = self.width * 2
        img.data = (
            np.full((self.height, self.width), self.depth_mm, dtype=np.uint16)
            .tobytes()
        )

        self.pub_info.publish(self.info)
        self.pub_img.publish(img)


def main() -> None:
    rclpy.init()
    node = SyntheticDepth()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
