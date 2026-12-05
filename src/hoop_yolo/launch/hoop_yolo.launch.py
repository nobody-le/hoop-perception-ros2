from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    default_config = PathJoinSubstitution(
        [FindPackageShare("hoop_yolo"), "config", "hoop.yaml"]
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument("config", default_value=default_config),
            DeclareLaunchArgument("model_path", default_value=""),
            DeclareLaunchArgument("target_frame", default_value="base_link"),
            Node(
                package="hoop_yolo",
                executable="hoop_yolo_node",
                name="hoop_yolo_node",
                output="screen",
                parameters=[
                    LaunchConfiguration("config"),
                    {
                        "model_path": LaunchConfiguration("model_path"),
                        "target_frame": LaunchConfiguration("target_frame"),
                    },
                ],
            ),
        ]
    )
