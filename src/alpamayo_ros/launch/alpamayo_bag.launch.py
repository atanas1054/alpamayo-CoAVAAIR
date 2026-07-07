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
    num_diffusion_steps = LaunchConfiguration("num_diffusion_steps", default="5")
    use_greedy_decode = LaunchConfiguration("use_greedy_decode", default="true")
    max_generation_length = LaunchConfiguration("max_generation_length", default="64")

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
            DeclareLaunchArgument(
                "num_diffusion_steps",
                default_value="5",
                description=(
                    "Euler diffusion steps. Node default (5) is a latency preset; "
                    "the model's native/reference value is 10."
                ),
            ),
            DeclareLaunchArgument(
                "use_greedy_decode",
                default_value="true",
                description=(
                    "VLM decode strategy. Node default (true) is deterministic "
                    "greedy; NVIDIA's reference profile uses nucleus sampling "
                    "(false -> top_p=0.98, temperature=0.6)."
                ),
            ),
            DeclareLaunchArgument(
                "max_generation_length",
                default_value="64",
                description=(
                    "Max VLM generation tokens. Node default (64) can truncate "
                    "the CoT before <traj_future_start>; NVIDIA's reference "
                    "value is 256."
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
                        "num_diffusion_steps": num_diffusion_steps,
                        "use_greedy_decode": use_greedy_decode,
                        "max_generation_length": max_generation_length,
                    }
                ],
            ),
        ]
    )
