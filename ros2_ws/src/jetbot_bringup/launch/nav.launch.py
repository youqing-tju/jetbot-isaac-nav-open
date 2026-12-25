"""Conventional navigation mode (baseline).

slam:=True  map while navigating (slam_toolbox provides map->odom)
slam:=False requires existing map and AMCL (localization in original specification item d)

Usage: ros2 launch jetbot_bringup nav.launch.py slam:=True
Goal: click "Nav2 Goal" in rviz, or ros2 topic pub /goal_pose ...
"""

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution


def generate_launch_description():
    nav2_params = PathJoinSubstitution(
        [get_package_share_directory("jetbot_navigation"), "config", "nav2_params.yaml"]
    )
    slam = LaunchConfiguration("slam", default="True")

    slam_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [get_package_share_directory("slam_toolbox"), "launch", "online_async_launch.py"]
            )
        ),
        launch_arguments={
            "slam_params_file": PathJoinSubstitution(
                [get_package_share_directory("jetbot_navigation"), "config", "slam_toolbox.yaml"]
            ),
            "use_sim_time": "false",
        }.items(),
        condition=IfCondition(slam),
    )

    # Use navigation_launch rather than bringup_launch: slam_toolbox handles localization in SLAM mode,
    # so AMCL and a pre-existing map are not needed.
    navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [get_package_share_directory("nav2_bringup"), "launch", "navigation_launch.py"]
            )
        ),
        launch_arguments={"params_file": nav2_params, "use_sim_time": "false"}.items(),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("slam", default_value="True"),
            slam_launch,
            navigation,
        ]
    )
