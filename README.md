# pose_estimation_cobot

ROS 2 package for object pose estimation with RealSense and Lite6.

## Current status
- Package skeleton ready (`ament_python`)
- Node implemented: `object_pose_estimator`
- Node implemented: `segmentation`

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

## Next steps
- Add object detector/tracker input.
- Convert pixel detections + depth to 3D object poses in camera frame.
- Transform object poses from camera frame to robot base frame using TF.
