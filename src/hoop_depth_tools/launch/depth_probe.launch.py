from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    default_config = PathJoinSubstitution(
        [FindPackageShare("hoop_depth_tools"), "config", "astra_s.yaml"]
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "config",
                default_value=default_config,
                description="YAML with depth_probe parameters",
            ),
            DeclareLaunchArgument(
                "target_frame",
                default_value="base_link",
                description="Frame for the published point",
            ),
            Node(
                package="hoop_depth_tools",
                executable="depth_probe",
                name="depth_probe",
                output="screen",
                parameters=[
                    LaunchConfiguration("config"),
                    {"target_frame": LaunchConfiguration("target_frame")},
                ],
            ),
        ]
    )
