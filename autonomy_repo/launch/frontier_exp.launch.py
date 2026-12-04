#!/usr/bin/env python3
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("detect_rudolph", default_value="false"),

        # The robot's detector keeps publishing stop signs on /detector_bool.
        GroupAction(
            condition=IfCondition(LaunchConfiguration("detect_rudolph")),
            actions=[
                Node(
                    package="image_transport",
                    executable="republish",
                    arguments=["compressed", "raw"],
                    remappings=[("in/compressed", "/image/compressed"), ("out", "/rudolph_image")],
                ),
                Node(
                    package="asl_tb3_driver",
                    executable="detector.py",
                    name="rudolph_detector",
                    parameters=[{
                        # Course driver versions use either a string or a string array.
                        "target_class": "teddy bear",
                        "target_classes": ["teddy bear"],
                        "republish_img": False,
                    }],
                    remappings=[("/image", "/rudolph_image"), ("/detector_bool", "/rudolph_detected")],
                ),
                Node(
                    package="asl_tb3_driver",
                    executable="detector.py",
                    name="pedestrian_detector",
                    parameters=[{
                        "target_class": "person",
                        "target_classes": ["person"],
                        "republish_img": False,
                    }],
                    remappings=[("/image", "/rudolph_image"), ("/detector_bool", "/pedestrian_detected")],
                ),
            ],
        ),

        # RViz to watch the map being built
        IncludeLaunchDescription(
            PathJoinSubstitution([FindPackageShare("asl_tb3_sim"), "launch", "rviz.launch.py"]),
            launch_arguments={"use_sim_time": use_sim_time}.items(),
        ),

        # publishes /state from TF
        Node(
            package="asl_tb3_lib",
            executable="state_publisher.py",
            parameters=[{"use_sim_time": use_sim_time}],
        ),

        # your navigator from HW2
        Node(
            package="autonomy_repo",
            executable="navigator.py",
            parameters=[{"use_sim_time": use_sim_time}],
        ),

        # frontier explorer, delayed so the map and navigator are up first
        TimerAction(
            period=5.0,
            actions=[
                Node(
                    package="autonomy_repo",
                    executable="frontier_explorer.py",
                    parameters=[{"use_sim_time": use_sim_time}],
                ),
            ],
        ),
    ])
