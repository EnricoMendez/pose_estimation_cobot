# pose_estimation_cobot

ROS 2 package for object pose estimation with RealSense and Lite6.

## Current status
- Package skeleton ready (`ament_python`)
- Node implemented: `object_pose_estimator`
- Node implemented: `segmentation`

## Recent changes (2026-02-26)
- Added launch file `launch/rviz_pose_estimation.launch.py` to start:
  - RealSense (`realsense2_camera/rs_launch.py`) with depth aligned to color.
  - Lite6 control stack (`xarm_controller/_robot_ros2_control.launch.py`).
  - `segmentation` and `object_pose_estimator` nodes.
  - RViz with `config/monitor.rviz`.
  - Static TF for hand-eye calibration from JSON.
- Added hand-eye calibration file `config/camera_offset.json`.
- Packaged launch/config resources in `setup.py` so they are installed with the package.
- Added runtime dependencies in `package.xml`: `launch`, `launch_ros`, `tf2_ros`, `realsense2_camera`, `rviz2`, `xarm_controller`.

## Recent changes (2026-02-20)
- `segmentation.py`
  - Fixed ROS/OpenCV conversion using `cv_bridge`.
  - Corrected HSV segmentation flow for red using two hue ranges.
  - Publishes binary mask in `/segmented_img` (`mono8`).
  - Publishes color masked image in `/segmented_img_overlay` (`bgr8`) where non-segmented pixels are black.
- `object_pose_estimator.py`
  - Replaced placeholder `PoseArray` output with real `PointCloud2` generation from color + aligned depth + camera intrinsics.
  - Publishes full point cloud in `/camera/camera/depth/color/points_from_images`.
  - Subscribes to `/segmented_img` and publishes segmented-object point cloud in `/camera/camera/depth/color/points_segmented`.
  - Added parameters for topics and `pixel_stride` downsampling.
  - Uses aligned depth topic by default: `/camera/camera/aligned_depth_to_color/image_raw`.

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

Run segmentation node:
```bash
ros2 run pose_estimation_cobot segmentation
```

Run full stack (camera + robot + nodes + RViz):
```bash
ros2 launch pose_estimation_cobot rviz_pose_estimation.launch.py robot_ip:=192.168.0.12
```

Optional launch args:
- `robot_ip`: Lite6 controller IP.
- `add_gripper`: enable/disable gripper in xArm launch (`true`/`false`).
- `calibration_file`: path to hand-eye JSON (default: `config/camera_offset.json`).
- `rviz_config_file`: path to RViz config (default: `config/monitor.rviz`).

## Next steps
- Add object detector/tracker input.
- Convert pixel detections + depth to 3D object poses in camera frame.
- Transform object poses from camera frame to robot base frame using TF.
