"""RL 导航模式：Nav2 全局规划保留，局部控制换成 PPO 策略节点。

与经典模式的差别：不起 controller_server / bt_navigator / behavior_server，
由 rl_controller_node 直接向 planner_server 请求全局路径并输出 /cmd_vel。

用法: ros2 launch jetbot_bringup rl_nav.launch.py model_path:=~/jetbot-isaac-nav/runs/.../best_model.zip
目标点: ros2 topic pub /goal_pose geometry_msgs/PoseStamped ...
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
