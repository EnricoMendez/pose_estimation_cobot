from glob import glob
from setuptools import find_packages, setup

package_name = 'pose_estimation_cobot'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*.json')),
        ('share/' + package_name + '/config', glob('config/*.rviz')),
        ('share/' + package_name, ['README.md']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='enrico',
    maintainer_email='enrico.mendez@outlook.es',
    description='Object pose estimation utilities for RealSense and Lite6 in ROS 2.',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'object_pose_estimator = pose_estimation_cobot.object_pose_estimator:main',
            'segmentation = pose_estimation_cobot.segmentation:main',
        ],
    },
)
