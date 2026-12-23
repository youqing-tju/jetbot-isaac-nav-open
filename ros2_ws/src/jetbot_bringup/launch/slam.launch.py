"""建图模式：slam_toolbox 在线异步建图 + rviz。

前置：run_sim.py 已在跑（提供 /scan /odom /tf）。
用法: ros2 launch jetbot_bringup slam.launch.py
键盘遥控另开终端: ros2 run teleop_twist_keyboard teleop_twist_keyboard
存图: ros2 run nav2_map_server map_saver_cli -f maps/room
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
