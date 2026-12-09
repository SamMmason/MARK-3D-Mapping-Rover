
#!/usr/bin/env python3

import os
import sys

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():

    # --------------------------------------------------
    # Package directories
    # --------------------------------------------------

    osr_share = get_package_share_directory('osr_bringup')
    zed_share = get_package_share_directory('zed_wrapper')

    config_dir = os.path.join(osr_share, 'config')

    # Location of your existing control.py
    control_path = os.path.expanduser(
        '~/osr_ws/src/osr-rover-code/ROS/osr_control/osr_control/control.py'
    )

    if not os.path.isfile(control_path):
        raise FileNotFoundError(
            f'Cannot find control.py: {control_path}'
        )

    # --------------------------------------------------
    # Parameters
    # --------------------------------------------------

    depth_topic = LaunchConfiguration('depth_topic')
    stop_distance = LaunchConfiguration('stop_distance_m')

    linear_scale = LaunchConfiguration('linear_scale')
    angular_scale = LaunchConfiguration('angular_scale')
    rotate_scale = LaunchConfiguration('rotate_scale')

    enable_button = LaunchConfiguration('enable_button')

    # --------------------------------------------------
    # Launch
    # --------------------------------------------------

    return LaunchDescription([

        DeclareLaunchArgument(
            'depth_topic',
            default_value='/zed/zed_node/depth/depth_registered'
        ),

        DeclareLaunchArgument(
            'stop_distance_m',
            default_value='0.5'
        ),

        # Original OSR joystick velocity scales
        DeclareLaunchArgument(
            'linear_scale',
            default_value='0.4'
        ),

        DeclareLaunchArgument(
            'angular_scale',
            default_value='1.25'
        ),

        DeclareLaunchArgument(
            'rotate_scale',
            default_value='0.25'
        ),

        # Original OSR enable button: A
        DeclareLaunchArgument(
            'enable_button',
            default_value='0'
        ),

        LogInfo(
            msg='Starting JPL OSR with ZED 2i collision avoidance'
        ),

        # ==============================================
        # ZED 2i Camera
        # ==============================================

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(
                    zed_share,
                    'launch',
                    'zed_camera.launch.py'
                )
            ),
            launch_arguments={
                'camera_model': 'zed2i'
            }.items()
        ),

        # ==============================================
        # Xbox Bluetooth Joystick
        # ==============================================

        Node(
            package='joy',
            executable='joy_node',
            name='joy_node',
            output='screen',
            parameters=[
                {
                    'device_id': 0,
                    'deadzone': 0.05,
                    'autorepeat_rate': 100.0
                }
            ]
        ),

        # ==============================================
        # RoboClaw Motor Controllers
        # ==============================================

        Node(
            package='osr_control',
            executable='roboclaw_wrapper',
            name='roboclaw_wrapper',
            parameters=[
                os.path.join(
                    config_dir,
                    'roboclaw_params.yaml'
                )
            ],
            output='screen'
        ),

        # ==============================================
        # PCA9685 Servo Interface
        # ==============================================

        Node(
            package='osr_control',
            executable='pca9685_interface',
            name='pca9685_interface',
            parameters=[
                os.path.join(
                    config_dir,
                    'pca9685_params.yaml'
                )
            ],
            output='screen'
        ),

        # ==============================================
        # Steering Servo Controller
        # ==============================================

        Node(
            package='osr_control',
            executable='servo_control',
            name='servo_wrapper',
            parameters=[
                {
                    'centered_pulse_widths': [
                        160,
                        115,
                        160,
                        115
                    ]
                }
            ],
            output='screen'
        ),

        # ==============================================
        # JPL Rover Kinematics
        # ==============================================

        Node(
            package='osr_control',
            executable='rover',
            name='rover',
            parameters=[
                os.path.join(
                    config_dir,
                    'osr_params.yaml'
                ),
                {
                    'enable_odometry': False,
                    'publish_transform': False
                }
            ],
            output='screen'
        ),

        # ==============================================
        # Combined Joystick + ZED Controller
        # Replaces teleop_twist_joy
        # ==============================================

        ExecuteProcess(
            cmd=[
                sys.executable,
                '-u',
                control_path,
                '--ros-args',

                # ZED depth input
                '-p',
                ['depth_topic:=', depth_topic],

                '-p',
                ['stop_distance_m:=', stop_distance],

                # Original NASA joystick axes
                '-p', 'linear_axis:=1',
                '-p', 'steering_axis:=0',
                '-p', 'rotate_axis:=3',

                # Original NASA velocity scales
                '-p',
                ['linear_scale:=', linear_scale],

                '-p',
                ['angular_scale:=', angular_scale],

                '-p',
                ['rotate_scale:=', rotate_scale],

                # A button enables motion
                '-p',
                ['enable_button:=', enable_button],

                # ZED collision prevention enabled
                '-p', 'safety_enabled:=true',
            ],
            name='control_process',
            output='screen',
            emulate_tty=True
        ),

    ])
