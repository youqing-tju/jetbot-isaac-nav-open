"""Mapping mode: slam_toolbox online asynchronous mapping + rviz.

Prerequisite: run_sim.py running (provides /scan /odom /tf).
Usage: ros2 launch jetbot_bringup slam.launch.py
Keyboard teleoperation in another terminal: ros2 run teleop_twist_keyboard teleop_twist_keyboard
Save map: ros2 run nav2_map_server map_saver_cli -f maps/room
"""

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution


def generate_launch_description():
    slam_params = PathJoinSubstitution(
        [get_package_share_directory("jetbot_navigation"), "config", "slam_toolbox.yaml"]
    )

    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [get_package_share_directory("slam_toolbox"), "launch", "online_async_launch.py"]
            )
        ),
        launch_arguments={"slam_params_file": slam_params, "use_sim_time": "false"}.items(),
    )

    return LaunchDescription([slam])
