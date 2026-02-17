# pose_estimation_cobot

ROS 2 package for object pose estimation with RealSense and Lite6.

## Current status
- Package skeleton ready (`ament_python`)
- Initial node implemented: `object_pose_estimator`
- Subscribes to:
  - `/camera/camera/color/image_rect_raw`
  - `/camera/camera/aligned_depth_to_color/image_raw`
  - `/camera/camera/color/camera_info`
- Publishes:
  - `/estimated_object_poses` (`geometry_msgs/PoseArray`)

## Build
```bash
cd ~/dev_ws
colcon build --packages-select pose_estimation_cobot
source install/setup.bash
```

## Run
```bash
ros2 run pose_estimation_cobot object_pose_estimator
```

## Next steps
- Add object detector/tracker input.
- Convert pixel detections + depth to 3D object poses in camera frame.
- Transform object poses from camera frame to robot base frame using TF.
