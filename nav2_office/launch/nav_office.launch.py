"""Launch the Office Nav2 planner and controller without the behavior tree."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params_file = LaunchConfiguration("params_file")
    map_file = LaunchConfiguration("map_file")

    def node(package, executable, name, extra_params=None):
        params = [params_file]
        if extra_params:
            params.append(extra_params)
        return Node(
            package=package, executable=executable, name=name,
            output="screen", parameters=params,
            arguments=["--ros-args", "--log-level", "info"],
        )

    return LaunchDescription([
        DeclareLaunchArgument(
            "params_file",
            default_value="nav2_office/config/nav2_params.yaml",
        ),
        DeclareLaunchArgument(
            "map_file",
            default_value="nav2_office/map/office_nav.yaml",
        ),
        node("nav2_map_server", "map_server", "map_server", {"yaml_filename": map_file}),
        node("nav2_amcl", "amcl", "amcl"),
        node("nav2_planner", "planner_server", "planner_server"),
        node("nav2_controller", "controller_server", "controller_server"),
        Node(
            package="nav2_lifecycle_manager", executable="lifecycle_manager",
            name="lifecycle_manager_localization", output="screen",
            parameters=[params_file, {
                "use_sim_time": True, "autostart": True,
                "node_names": ["map_server", "amcl"],
            }],
        ),
        Node(
            package="nav2_lifecycle_manager", executable="lifecycle_manager",
            name="lifecycle_manager_navigation", output="screen",
            parameters=[params_file, {
                "use_sim_time": True, "autostart": True,
                "node_names": ["planner_server", "controller_server"],
            }],
        ),
    ])
