import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def generate_launch_description():

    pkg_dir    = Path(__file__).parent.parent
    urdf_xacro = str(pkg_dir / "urdf" / "ugv.urdf.xacro")
    world_file = str(pkg_dir / "worlds" / "obstacles.world.sdf")
    bridge_cfg = str(pkg_dir / "config" / "bridge.yaml")

    robot_description = xacro.process_file(urdf_xacro).toxml()

    spawn_x   = DeclareLaunchArgument("spawn_x",   default_value="-3.0")
    spawn_y   = DeclareLaunchArgument("spawn_y",   default_value="-3.0")
    spawn_z   = DeclareLaunchArgument("spawn_z",   default_value="0.07")
    spawn_yaw = DeclareLaunchArgument("spawn_yaw", default_value="0.0")

    # -s = solo servidor, sin GUI
    gazebo = ExecuteProcess(
        cmd=["gz", "sim", "-r", world_file, "--verbose", "1"],
        output="screen",
    )

    spawn_robot = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-string", robot_description,
            "-name",   "ugv",
            "-x",      LaunchConfiguration("spawn_x"),
            "-y",      LaunchConfiguration("spawn_y"),
            "-z",      LaunchConfiguration("spawn_z"),
            "-Y",      LaunchConfiguration("spawn_yaw"),
        ],
        output="screen",
    )

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        parameters=[{"config_file": bridge_cfg}],
        output="screen",
    )

    robot_state_pub = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": robot_description}],
        output="screen",
    )

    return LaunchDescription([
        spawn_x, spawn_y, spawn_z, spawn_yaw,
        gazebo,
        spawn_robot,
        bridge,
        robot_state_pub,
    ])
