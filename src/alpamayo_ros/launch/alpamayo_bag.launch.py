import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _alpamayo_runtime_env() -> dict[str, str]:
    root = os.environ.get("ALPAMAYO_AUTOWARE_ROOT", "/home/atpo01/alpamayo-autoware")
    python_paths = [
        os.path.join(root, "src"),
        os.path.join(root, "a1_5_venv", "lib", "python3.10", "site-packages"),
    ]
    existing_pythonpath = os.environ.get("PYTHONPATH")
    if existing_pythonpath:
        python_paths.append(existing_pythonpath)
    return {"PYTHONPATH": ":".join(python_paths)}


def generate_launch_description() -> LaunchDescription:
    """Launch Alpamayo against the checked-in sample rosbag topic layout."""
    model_name = LaunchConfiguration(
        "model_name",
        default="/home/atpo01/alpamayo-autoware/models/Alpamayo-1.5-10B",
    )
    use_sim_time = LaunchConfiguration("use_sim_time", default="true")
    osm_route_path = LaunchConfiguration("osm_route_path", default="")

    camera_topics = [
        "/sensing/camera/camera0/image_rect_color/compressed",  # front camera (a0, yaw=0°)
    ]

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "model_name",
                default_value="/home/atpo01/alpamayo-autoware/models/Alpamayo-1.5-10B",
                description="Local model directory or Hugging Face model id.",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="true",
                description="Use /clock from rosbag replay.",
            ),
            DeclareLaunchArgument(
                "osm_route_path",
                default_value="",
                description=(
                    "Optional OpenStreetMap route JSON (from "
                    "scripts/build_osm_route.py). When set, the node conditions "
                    "the model on dynamic turn-by-turn navigation instructions."
                ),
            ),
            Node(
                package="alpamayo_ros",
                executable="gnss_odometry_bridge",
                name="gnss_odometry_bridge",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": use_sim_time,
                        "fix_topic": "/sensing/gnss/nav_sat_fix",
                        "heading_topic": "/sensing/gnss/navheading",
                        "velocity_topic": "/sensing/gnss/fix_velocity",
                        "odometry_topic": "/localization/kinematic_state",
                        "publish_rate_hz": 50.0,
                    }
                ],
            ),
            Node(
                package="alpamayo_ros",
                executable="alpamayo_node",
                name="alpamayo_node",
                output="screen",
                additional_env=_alpamayo_runtime_env(),
                parameters=[
                    {
                        "use_sim_time": use_sim_time,
                        "model_name": model_name,
                        "camera_topics": camera_topics,
                        "camera_indices": [1],
                        "odometry_topic": "/localization/kinematic_state",
                        "trajectory_topic": "/alpamayo/predicted_trajectory",
                        "cot_topic": "/alpamayo/reasoning",
                        "cot_with_stamped_topic": "/alpamayo/reasoning_stamped",
                        "inference_period_sec": 1.0,
                        "osm_route_path": osm_route_path,
                    }
                ],
            ),
        ]
    )
