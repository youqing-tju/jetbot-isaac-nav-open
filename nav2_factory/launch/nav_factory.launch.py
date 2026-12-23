"""Nav2 for the factory JetBot -- plan A baseline (and plan B's global planner).

Directly starts the six nodes plus two lifecycle managers (we intentionally do NOT
use nav2_bringup's nested launch files: they hide parameters and slow debugging).
All nodes consume nav2_factory/config/nav2_params.yaml; the map file comes from the
launch argument (default: the repo's ground-truth nav map).

    ros2 launch nav_factory.launch.py \
        params_file:=/path/nav2_params.yaml map_file:=/path/factory_map_nav.yaml
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params_file = LaunchConfiguration('params_file')
    map_file = LaunchConfiguration('map_file')

    localization_nodes = ['map_server', 'amcl']
    navigation_nodes = ['planner_server', 'controller_server',
                        'behavior_server', 'bt_navigator']

    def nav_node(package, executable, name, extra_params=None):
        params = [params_file]
        if extra_params:
            params.append(extra_params)
        return Node(package=package, executable=executable, name=name,
                    output='screen', parameters=params,
                    arguments=['--ros-args', '--log-level', 'info'])

    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value='nav2_factory/config/nav2_params.yaml',
            description='Nav2 parameter file (absolute path recommended)'),
        DeclareLaunchArgument(
            'map_file',
            default_value='factory_slam/maps/factory_map_nav.yaml',
            description='map YAML for map_server (absolute path recommended)'),

        nav_node('nav2_map_server', 'map_server', 'map_server',
                 extra_params={'yaml_filename': map_file}),
        nav_node('nav2_amcl', 'amcl', 'amcl'),
        nav_node('nav2_planner', 'planner_server', 'planner_server'),
        nav_node('nav2_controller', 'controller_server', 'controller_server'),
        nav_node('nav2_behaviors', 'behavior_server', 'behavior_server'),
        nav_node('nav2_bt_navigator', 'bt_navigator', 'bt_navigator'),

        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_localization', output='screen',
             parameters=[params_file, {'use_sim_time': True,
                                       'autostart': True,
                                       'node_names': localization_nodes}]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_navigation', output='screen',
             parameters=[params_file, {'use_sim_time': True,
                                       'autostart': True,
                                       'node_names': navigation_nodes}]),
    ])
