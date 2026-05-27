import os

from launch import LaunchDescription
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
    """Launch Alpamayo node that listens to live camera + odometry topics."""
    # Camera topics and their corresponding camera indices:
    # 0=Front left, 1=Front, 2=Front right, 3=Rear left, 4=Rear, 5=Rear right, 6=Front telephoto
    default_camera_topics = [
        "/sensing/camera/camera3/image_raw/compressed",   # cross_left  -> index 0
        "/sensing/camera/camera1/image_raw/compressed",   # front_wide  -> index 1
        "/sensing/camera/camera4/image_raw/compressed",   # cross_right -> index 2
        "/sensing/camera/camera2/image_raw/compressed",   # front_tele  -> index 6
    ]
    default_camera_indices = [0, 1, 2, 6]
    return LaunchDescription(
        [
            Node(
                package="alpamayo_ros",
                executable="alpamayo_node",
                name="alpamayo_node",
                output="screen",
                additional_env=_alpamayo_runtime_env(),
                parameters=[
                    {
                        "auto_run": True,
                        "camera_topics": default_camera_topics,
                        "camera_indices": default_camera_indices,
                        "odometry_topic": "/localization/kinematic_state",
                        "trajectory_topic": "/alpamayo/predicted_trajectory",
                        "cot_topic": "/alpamayo/reasoning",
                        "cot_with_stamped_topic": "/alpamayo/reasoning_stamped",
                        "inference_period_sec": 1.0,
                    }
                ],
            )
        ]
    )
