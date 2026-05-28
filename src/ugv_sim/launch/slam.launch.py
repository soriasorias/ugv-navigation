"""
slam.launch.py — Lanza slam_toolbox en modo mapping con auto-activación.
"""
from pathlib import Path
from launch import LaunchDescription
from launch.actions import TimerAction, ExecuteProcess
from launch_ros.actions import Node


def generate_launch_description():
    pkg_dir = Path(__file__).parent.parent
    slam_cfg = str(pkg_dir / "config" / "slam_params.yaml")

    slam = Node(
        package="slam_toolbox",
        executable="async_slam_toolbox_node",
        name="slam_toolbox",
        output="screen",
        parameters=[
            slam_cfg,
            {"use_sim_time": True},
        ],
    )

    configure = TimerAction(
        period=3.0,
        actions=[ExecuteProcess(
            cmd=["ros2", "lifecycle", "set", "/slam_toolbox", "configure"],
            output="screen",
        )]
    )

    activate = TimerAction(
        period=5.0,
        actions=[ExecuteProcess(
            cmd=["ros2", "lifecycle", "set", "/slam_toolbox", "activate"],
            output="screen",
        )]
    )

    return LaunchDescription([slam, configure, activate])
