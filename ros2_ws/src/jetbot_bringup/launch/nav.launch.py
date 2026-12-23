"""经典导航模式（baseline）。

slam:=True  边建图边导航（slam_toolbox 提供 map->odom）
slam:=False 需要已有地图，配合 amcl（任务书 d) 的"定位"环节）

用法: ros2 launch jetbot_bringup nav.launch.py slam:=True
目标点: rviz 里点 "Nav2 Goal"，或 ros2 topic pub /goal_pose ...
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

    # 用 navigation_launch 而非 bringup_launch：SLAM 模式下定位由 slam_toolbox 负责，
    # 不需要 amcl，也不需要预先提供地图文件。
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
