"""RL navigation mode: retain Nav2 global planning, replace local control with PPO policy node.

Unlike conventional mode, controller_server / bt_navigator / behavior_server are not started.
rl_controller_node requests global path directly from planner_server and publishes /cmd_vel.

Usage: ros2 launch jetbot_bringup rl_nav.launch.py model_path:=~/jetbot-isaac-nav/runs/.../best_model.zip
Goal: ros2 topic pub /goal_pose geometry_msgs/PoseStamped ...
"""

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    nav2_params = PathJoinSubstitution(
        [get_package_share_directory("jetbot_navigation"), "config", "nav2_params.yaml"]
    )
    model_path = LaunchConfiguration("model_path")

    planner = Node(
        package="nav2_planner",
        executable="planner_server",
        name="planner_server",
        output="screen",
        parameters=[nav2_params],
    )

    lifecycle = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_navigation",
        output="screen",
        parameters=[
            {"use_sim_time": False, "autostart": True, "node_names": ["planner_server"]}
        ],
    )

    rl_controller = Node(
        package="jetbot_rl_controller",
        executable="rl_controller_node",
        name="rl_controller",
        output="screen",
        parameters=[{"model_path": model_path, "use_sim_time": False}],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("model_path"),
            planner,
            lifecycle,
            rl_controller,
        ]
    )
