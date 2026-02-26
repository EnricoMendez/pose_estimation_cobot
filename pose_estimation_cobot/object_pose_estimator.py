import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField


class Object_pose_estimator(Node):
    def __init__(self):
        super().__init__('object_pose_estimator')
        self.get_logger().info('object_pose_estimator initialized')

        # Create variables
        self.bridge = CvBridge()
        self.latest_color = None
        self.latest_depth = None
        self.latest_camera_info = None
        self.latest_segmentation_mask = None

        # Define constants
        self.declare_parameter('color_topic', '/camera/camera/color/image_rect_raw')
        self.declare_parameter(
            'depth_topic', '/camera/camera/aligned_depth_to_color/image_raw'
        )
        self.declare_parameter('camera_info_topic', '/camera/camera/color/camera_info')
        self.declare_parameter('segmentation_topic', '/segmented_img')
        self.declare_parameter(
            'full_pointcloud_topic', '/camera/camera/depth/color/points_from_images'
        )
        self.declare_parameter(
            'segmented_pointcloud_topic', '/camera/camera/depth/color/points_segmented'
        )
        self.declare_parameter('pixel_stride', 1)
        self.timer_period = 0.2

        self.color_topic = str(self.get_parameter('color_topic').value)
        self.depth_topic = str(self.get_parameter('depth_topic').value)
        self.camera_info_topic = str(self.get_parameter('camera_info_topic').value)
        self.segmentation_topic = str(self.get_parameter('segmentation_topic').value)
        self.full_pointcloud_topic = str(self.get_parameter('full_pointcloud_topic').value)
        self.segmented_pointcloud_topic = str(
            self.get_parameter('segmented_pointcloud_topic').value
        )
        self.pixel_stride = max(1, int(self.get_parameter('pixel_stride').value))

        # Create publishers
        self.pub_full_pointcloud = self.create_publisher(
            PointCloud2, self.full_pointcloud_topic, 10
        )
        self.pub_segmented_pointcloud = self.create_publisher(
            PointCloud2, self.segmented_pointcloud_topic, 10
        )

        # Create subscribers
        self.sub_color_img = self.create_subscription(
            Image, self.color_topic, self.color_callback, 10
        )
        self.sub_depth_img = self.create_subscription(
            Image, self.depth_topic, self.depth_callback, 10
        )
        self.sub_camera_info = self.create_subscription(
            CameraInfo, self.camera_info_topic, self.camera_info_callback, 10
        )
        self.sub_segmentation_mask = self.create_subscription(
            Image, self.segmentation_topic, self.segmentation_callback, 10
        )
        self.timer = self.create_timer(self.timer_period, self.timer_callback)

    def color_callback(self, msg: Image):
        self.latest_color = msg

    def depth_callback(self, msg: Image):
        self.latest_depth = msg

    def camera_info_callback(self, msg: CameraInfo):
        self.latest_camera_info = msg

    def segmentation_callback(self, msg: Image):
        self.latest_segmentation_mask = msg

    def timer_callback(self):
        if (
            self.latest_color is None
            or self.latest_depth is None
            or self.latest_camera_info is None
        ):
            self.get_logger().info(
                f'Missing required input data: color={self.latest_color is not None}, depth={self.latest_depth is not None}, camera_info={self.latest_camera_info is not None}',
                throttle_duration_sec=5.0
            )
            return

        try:
            self.get_logger().info("Image received", once=True)
            color_bgr = self.bridge.imgmsg_to_cv2(
                self.latest_color, desired_encoding='bgr8'
            )
            depth = self.bridge.imgmsg_to_cv2(
                self.latest_depth, desired_encoding='passthrough'
            )
        except CvBridgeError as exc:
            self.get_logger().error(f"Failed to convert ROS image to cv2: {exc}")
            return

        if color_bgr.shape[:2] != depth.shape[:2]:
            self.get_logger().warn(
                f'Color/depth size mismatch: color={color_bgr.shape[:2]} depth={depth.shape[:2]}',
                throttle_duration_sec=5.0,
            )
            return

        if depth.dtype == np.uint16:
            depth_m = depth.astype(np.float32) * 0.001
        elif depth.dtype == np.float32:
            depth_m = depth
        else:
            self.get_logger().error(
                f'Unsupported depth dtype: {depth.dtype}. Expected uint16 or float32.'
            )
            return

        try:
            full_pc_msg = self.build_pointcloud(
                color_bgr=color_bgr,
                depth_m=depth_m,
                camera_info=self.latest_camera_info,
                stamp=self.latest_depth.header.stamp,
            )
        except ValueError as exc:
            self.get_logger().error(str(exc), throttle_duration_sec=5.0)
            return
        self.pub_full_pointcloud.publish(full_pc_msg)

        if self.latest_segmentation_mask is None:
            self.get_logger().info(
                'Segmentation mask not available yet',
                throttle_duration_sec=5.0,
            )
            return

        try:
            mask = self.bridge.imgmsg_to_cv2(
                self.latest_segmentation_mask, desired_encoding='mono8'
            )
        except CvBridgeError as exc:
            self.get_logger().error(
                f'Failed to convert segmentation mask to cv2: {exc}',
                throttle_duration_sec=5.0,
            )
            return

        if mask.shape != depth_m.shape:
            self.get_logger().warn(
                f'Segmentation/depth size mismatch: mask={mask.shape} depth={depth_m.shape}',
                throttle_duration_sec=5.0,
            )
            return

        segmented_mask = mask > 0
        if not np.any(segmented_mask):
            self.get_logger().info(
                'Segmentation mask has no active pixels',
                throttle_duration_sec=5.0,
            )
            return

        try:
            segmented_pc_msg = self.build_pointcloud(
                color_bgr=color_bgr,
                depth_m=depth_m,
                camera_info=self.latest_camera_info,
                stamp=self.latest_depth.header.stamp,
                extra_valid_mask=segmented_mask,
            )
        except ValueError as exc:
            self.get_logger().error(str(exc), throttle_duration_sec=5.0)
            return
        self.pub_segmented_pointcloud.publish(segmented_pc_msg)

    def build_pointcloud(
        self,
        color_bgr: np.ndarray,
        depth_m: np.ndarray,
        camera_info: CameraInfo,
        stamp,
        extra_valid_mask: np.ndarray = None,
    ) -> PointCloud2:
        k = camera_info.k
        fx = float(k[0])
        fy = float(k[4])
        cx = float(k[2])
        cy = float(k[5])

        if fx <= 0.0 or fy <= 0.0:
            raise ValueError('Invalid camera intrinsics in CameraInfo (fx/fy <= 0).')

        height, width = depth_m.shape
        v, u = np.indices((height, width), dtype=np.float32)

        if self.pixel_stride > 1:
            step = self.pixel_stride
            u = u[::step, ::step]
            v = v[::step, ::step]
            depth_m = depth_m[::step, ::step]
            color_bgr = color_bgr[::step, ::step]
            if extra_valid_mask is not None:
                extra_valid_mask = extra_valid_mask[::step, ::step]

        valid = np.isfinite(depth_m) & (depth_m > 0.0)
        if extra_valid_mask is not None:
            valid = valid & extra_valid_mask
        z = depth_m[valid]
        x = (u[valid] - cx) * z / fx
        y = (v[valid] - cy) * z / fy

        colors = color_bgr[valid]
        b = colors[:, 0].astype(np.uint32)
        g = colors[:, 1].astype(np.uint32)
        r = colors[:, 2].astype(np.uint32)
        rgb_uint32 = (r << 16) | (g << 8) | b
        rgb_float32 = rgb_uint32.view(np.float32)

        points = np.empty(
            x.shape[0],
            dtype=[('x', np.float32), ('y', np.float32), ('z', np.float32), ('rgb', np.float32)],
        )
        points['x'] = x.astype(np.float32)
        points['y'] = y.astype(np.float32)
        points['z'] = z.astype(np.float32)
        points['rgb'] = rgb_float32

        msg = PointCloud2()
        msg.header.stamp = stamp
        msg.header.frame_id = camera_info.header.frame_id
        msg.height = 1
        msg.width = points.shape[0]
        msg.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 16
        msg.row_step = msg.point_step * msg.width
        msg.is_dense = True
        msg.data = points.tobytes()
        return msg


def main(args=None):
    # Required lines for any node
    rclpy.init(args=args)
    node = Object_pose_estimator()
    rclpy.spin(node)
    # Optional but good practices
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
