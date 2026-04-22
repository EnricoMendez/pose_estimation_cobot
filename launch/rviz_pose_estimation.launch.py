import json
import math
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _create_hand_eye_static_tf(context):
    calibration_file = Path(LaunchConfiguration('calibration_file').perform(context))
    if not calibration_file.exists():
        raise FileNotFoundError(
            f'Calibration file not found: {calibration_file}'
        )

    with calibration_file.open('r', encoding='utf-8') as f:
        data = json.load(f)

    gripper_to_camera = data['gripper_to_camera']
    frames = data['frames']

    x, y, z = gripper_to_camera['translation_xyz']
    if 'rotation_xyz' in gripper_to_camera:
        roll, pitch, yaw = gripper_to_camera['rotation_xyz']
        qx, qy, qz, qw = _quaternion_from_rpy(roll, pitch, yaw)
    else:
        qx, qy, qz, qw = gripper_to_camera['quaternion_xyzw']
    parent_frame = frames['ee_frame']
    child_frame = frames['result_child_frame']

    return [
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='hand_eye_static_tf_pub',
            arguments=[
                str(x),
                str(y),
                str(z),
                str(qx),
                str(qy),
                str(qz),
                str(qw),
                parent_frame,
                child_frame,
            ],
        )
    ]


def _quaternion_from_rpy(roll: float, pitch: float, yaw: float):
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return qx, qy, qz, qw


def generate_launch_description():
    robot_ip_arg = DeclareLaunchArgument(
        'robot_ip',
        default_value='192.168.0.12',
        description='IP address of Lite6 controller',
    )
    add_gripper_arg = DeclareLaunchArgument(
        'add_gripper',
        default_value='true',
        description='Enable xArm gripper in the xarm_controller launch',
    )
    calibration_file_arg = DeclareLaunchArgument(
        'calibration_file',
        default_value=PathJoinSubstitution(
            [
                FindPackageShare('pose_estimation_cobot'),
                'config',
                'camera_offset.json',
            ]
        ),
        description='Path to hand-eye calibration JSON file',
    )
    rviz_config_file_arg = DeclareLaunchArgument(
        'rviz_config_file',
        default_value=PathJoinSubstitution(
            [
                FindPackageShare('pose_estimation_cobot'),
                'config',
                'monitor.rviz',
            ]
        ),
        description='RViz config file path',
    )
    max_tf_fallback_age_sec_arg = DeclareLaunchArgument(
        'max_tf_fallback_age_sec',
        default_value='10.0',
        description='Maximum age in seconds for using the latest available TF fallback',
    )

    realsense_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [
                    FindPackageShare('realsense2_camera'),
                    'launch',
                    'rs_launch.py',
                ]
            )
        ),
        launch_arguments={
            'depth_module.depth_profile': '640x480x15',
            'depth_module.color_profile': '640x480x15',
            'align_depth.enable': 'true',
            'enable_sync': 'true',
            'pointcloud.enable': 'false',
        }.items(),
    )

    xarm_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [
                    FindPackageShare('xarm_controller'),
                    'launch',
                    '_robot_ros2_control.launch.py',
                ]
            )
        ),
        launch_arguments={
            'robot_ip': LaunchConfiguration('robot_ip'),
            'dof': '6',
            'robot_type': 'lite',
            'add_gripper': LaunchConfiguration('add_gripper'),
        }.items(),
    )

    segmentation_node = Node(
        package='pose_estimation_cobot',
        executable='segmentation',
        name='segmentation',
        output='screen',
    )

    object_pose_estimator_node = Node(
        package='pose_estimation_cobot',
        executable='object_pose_estimator',
        name='object_pose_estimator',
        output='screen',
        parameters=[
            {
                'max_tf_fallback_age_sec': LaunchConfiguration('max_tf_fallback_age_sec'),
            }
        ],
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', LaunchConfiguration('rviz_config_file')],
    )

    return LaunchDescription([
        robot_ip_arg,
        add_gripper_arg,
        calibration_file_arg,
        rviz_config_file_arg,
        max_tf_fallback_age_sec_arg,
        realsense_launch,
        xarm_launch,
        segmentation_node,
        object_pose_estimator_node,
        rviz_node,
        OpaqueFunction(function=_create_hand_eye_static_tf),
    ])
