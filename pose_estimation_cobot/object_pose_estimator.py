import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped, Pose, PoseArray
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


class Object_pose_estimator(Node):
    def __init__(self):
        super().__init__('object_pose_estimator')
        self.get_logger().info('object_pose_estimator initialized')

        # Create variables
        self.bridge = CvBridge()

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
        self.declare_parameter(
            'segmented_centroid_topic', '/camera/camera/depth/color/points_segmented_centroid'
        )
        self.declare_parameter(
            'segmented_centroids_topic',
            '/camera/camera/depth/color/points_segmented_centroids',
        )
        self.declare_parameter(
            'segmented_centroid_marker_topic',
            '/camera/camera/depth/color/points_segmented_centroid_marker',
        )
        self.declare_parameter('world_frame', 'link_base')
        self.declare_parameter('pixel_stride', 1)
        self.declare_parameter('sync_queue_size', 10)
        self.declare_parameter('sync_slop_sec', 0.1)
        self.declare_parameter('tf_lookup_timeout_sec', 0.1)
        self.declare_parameter('use_latest_tf_fallback', True)
        self.declare_parameter('max_tf_fallback_age_sec', 0.1)
        self.declare_parameter('centroid_marker_scale_m', 0.03)
        self.declare_parameter('min_blob_area_px', 25)
        self.declare_parameter(
            'segmented_centroid_markers_topic',
            '/camera/camera/depth/color/points_segmented_centroid_markers',
        )

        self.color_topic = str(self.get_parameter('color_topic').value)
        self.depth_topic = str(self.get_parameter('depth_topic').value)
        self.camera_info_topic = str(self.get_parameter('camera_info_topic').value)
        self.segmentation_topic = str(self.get_parameter('segmentation_topic').value)
        self.full_pointcloud_topic = str(self.get_parameter('full_pointcloud_topic').value)
        self.segmented_pointcloud_topic = str(
            self.get_parameter('segmented_pointcloud_topic').value
        )
        self.segmented_centroid_topic = str(
            self.get_parameter('segmented_centroid_topic').value
        )
        self.segmented_centroids_topic = str(
            self.get_parameter('segmented_centroids_topic').value
        )
        self.segmented_centroid_marker_topic = str(
            self.get_parameter('segmented_centroid_marker_topic').value
        )
        self.world_frame = str(self.get_parameter('world_frame').value)
        self.pixel_stride = max(1, int(self.get_parameter('pixel_stride').value))
        self.sync_queue_size = max(2, int(self.get_parameter('sync_queue_size').value))
        self.sync_slop_sec = max(0.0, float(self.get_parameter('sync_slop_sec').value))
        self.tf_lookup_timeout = Duration(
            seconds=max(0.0, float(self.get_parameter('tf_lookup_timeout_sec').value))
        )
        self.use_latest_tf_fallback = bool(
            self.get_parameter('use_latest_tf_fallback').value
        )
        self.max_tf_fallback_age_ns = int(
            max(0.0, float(self.get_parameter('max_tf_fallback_age_sec').value)) * 1e9
        )
        self.centroid_marker_scale_m = max(
            0.001, float(self.get_parameter('centroid_marker_scale_m').value)
        )
        self.min_blob_area_px = max(1, int(self.get_parameter('min_blob_area_px').value))
        self.segmented_centroid_markers_topic = str(
            self.get_parameter('segmented_centroid_markers_topic').value
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Create publishers
        self.pub_full_pointcloud = self.create_publisher(
            PointCloud2, self.full_pointcloud_topic, 10
        )
        self.pub_segmented_pointcloud = self.create_publisher(
            PointCloud2, self.segmented_pointcloud_topic, 10
        )
        self.pub_segmented_centroid = self.create_publisher(
            PointStamped, self.segmented_centroid_topic, 10
        )
        self.pub_segmented_centroids = self.create_publisher(
            PoseArray, self.segmented_centroids_topic, 10
        )
        self.pub_segmented_centroid_marker = self.create_publisher(
            Marker, self.segmented_centroid_marker_topic, 10
        )
        self.pub_segmented_centroid_markers = self.create_publisher(
            MarkerArray, self.segmented_centroid_markers_topic, 10
        )
        self.last_marker_count = 0

        # Create subscribers
        self.sub_color_img = Subscriber(
            self, Image, self.color_topic
        )
        self.sub_depth_img = Subscriber(
            self, Image, self.depth_topic
        )
        self.sub_camera_info = Subscriber(
            self, CameraInfo, self.camera_info_topic
        )
        self.sub_segmentation_mask = Subscriber(
            self, Image, self.segmentation_topic
        )
        self.sync = ApproximateTimeSynchronizer(
            [
                self.sub_color_img,
                self.sub_depth_img,
                self.sub_camera_info,
                self.sub_segmentation_mask,
            ],
            queue_size=self.sync_queue_size,
            slop=self.sync_slop_sec,
        )
        self.sync.registerCallback(self.synced_callback)
        self.get_logger().info(
            'Configured approximate sync '
            f'(queue_size={self.sync_queue_size}, slop={self.sync_slop_sec:.3f}s)'
        )

    def synced_callback(
        self,
        color_msg: Image,
        depth_msg: Image,
        camera_info_msg: CameraInfo,
        segmentation_msg: Image,
    ):
        try:
            self.get_logger().info('Synchronized image set received', once=True)
            color_bgr = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding='bgr8')
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        except CvBridgeError as exc:
            self.get_logger().error(f'Failed to convert ROS image to cv2: {exc}')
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
                camera_info=camera_info_msg,
                stamp=depth_msg.header.stamp,
            )
        except ValueError as exc:
            self.get_logger().error(str(exc), throttle_duration_sec=5.0)
            return
        self.pub_full_pointcloud.publish(full_pc_msg)

        try:
            mask = self.bridge.imgmsg_to_cv2(segmentation_msg, desired_encoding='mono8')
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
            self.publish_centroid_marker_array([], depth_msg.header.stamp)
            return

        try:
            x_seg, y_seg, z_seg, colors_seg = self.project_points(
                color_bgr=color_bgr,
                depth_m=depth_m,
                camera_info=camera_info_msg,
                extra_valid_mask=segmented_mask,
            )
        except ValueError as exc:
            self.get_logger().error(str(exc), throttle_duration_sec=5.0)
            return
        segmented_pc_msg = self.build_pointcloud_from_projected(
            x=x_seg,
            y=y_seg,
            z=z_seg,
            colors=colors_seg,
            camera_info=camera_info_msg,
            stamp=depth_msg.header.stamp,
        )
        self.pub_segmented_pointcloud.publish(segmented_pc_msg)

        blob_masks = self.extract_blob_masks(segmented_mask)
        if not blob_masks:
            self.get_logger().info(
                'No segmented blobs survived area filtering',
                throttle_duration_sec=5.0,
            )
            self.publish_centroid_marker_array([], depth_msg.header.stamp)
            return

        self.publish_segmented_centroids(
            blob_masks=blob_masks,
            color_bgr=color_bgr,
            depth_m=depth_m,
            camera_info=camera_info_msg,
            stamp=depth_msg.header.stamp,
            frame_id=camera_info_msg.header.frame_id,
        )

    def extract_blob_masks(self, segmented_mask: np.ndarray):
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            segmented_mask.astype(np.uint8),
            connectivity=8,
        )
        blob_masks = []
        for label_idx in range(1, num_labels):
            area_px = int(stats[label_idx, cv2.CC_STAT_AREA])
            if area_px < self.min_blob_area_px:
                continue
            blob_masks.append(labels == label_idx)
        return blob_masks

    def project_points(
        self,
        color_bgr: np.ndarray,
        depth_m: np.ndarray,
        camera_info: CameraInfo,
        extra_valid_mask: np.ndarray = None,
    ):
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

        return x, y, z, colors

    def build_pointcloud_from_projected(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        colors: np.ndarray,
        camera_info: CameraInfo,
        stamp,
    ) -> PointCloud2:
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

    def build_pointcloud(
        self,
        color_bgr: np.ndarray,
        depth_m: np.ndarray,
        camera_info: CameraInfo,
        stamp,
        extra_valid_mask: np.ndarray = None,
    ) -> PointCloud2:
        x, y, z, colors = self.project_points(
            color_bgr=color_bgr,
            depth_m=depth_m,
            camera_info=camera_info,
            extra_valid_mask=extra_valid_mask,
        )
        return self.build_pointcloud_from_projected(
            x=x,
            y=y,
            z=z,
            colors=colors,
            camera_info=camera_info,
            stamp=stamp,
        )

    def publish_segmented_centroids(
        self,
        blob_masks,
        color_bgr: np.ndarray,
        depth_m: np.ndarray,
        camera_info: CameraInfo,
        stamp,
        frame_id: str,
    ) -> None:
        centroid_world_points = []
        tf_failed_count = 0
        empty_blob_count = 0

        for blob_idx, blob_mask in enumerate(blob_masks):
            try:
                x, y, z, _ = self.project_points(
                    color_bgr=color_bgr,
                    depth_m=depth_m,
                    camera_info=camera_info,
                    extra_valid_mask=blob_mask,
                )
            except ValueError as exc:
                self.get_logger().error(str(exc), throttle_duration_sec=5.0)
                return

            if x.size == 0:
                empty_blob_count += 1
                continue

            centroid_msg = PointStamped()
            centroid_msg.header.stamp = stamp
            centroid_msg.header.frame_id = frame_id
            centroid_msg.point.x = float(np.mean(x))
            centroid_msg.point.y = float(np.mean(y))
            centroid_msg.point.z = float(np.mean(z))
            centroid_world = self.transform_point_to_world(centroid_msg)
            if centroid_world is None:
                tf_failed_count += 1
                continue

            self.pub_segmented_centroid.publish(centroid_world)
            self.pub_segmented_centroid_marker.publish(
                self.build_centroid_marker(centroid_world, marker_id=blob_idx)
            )
            centroid_world_points.append(centroid_world)

        if not centroid_world_points:
            if tf_failed_count > 0:
                self.get_logger().warn(
                    'Blob centroid(s) were computed, but could not be transformed to '
                    f'{self.world_frame}. Consider increasing max_tf_fallback_age_sec.',
                    throttle_duration_sec=5.0,
                )
            elif empty_blob_count > 0:
                self.get_logger().info(
                    'Segmented blob(s) had no valid depth points for centroid estimation',
                    throttle_duration_sec=5.0,
                )

        self.publish_segmented_centroids_array(centroid_world_points, stamp)
        self.publish_centroid_marker_array(centroid_world_points, stamp)

    def publish_segmented_centroids_array(self, point_msgs, stamp) -> None:
        pose_array = PoseArray()
        pose_array.header.stamp = stamp
        pose_array.header.frame_id = self.world_frame

        for point_msg in point_msgs:
            pose = Pose()
            pose.position.x = point_msg.point.x
            pose.position.y = point_msg.point.y
            pose.position.z = point_msg.point.z
            pose.orientation.w = 1.0
            pose_array.poses.append(pose)

        self.pub_segmented_centroids.publish(pose_array)

    def publish_centroid_marker_array(self, point_msgs, stamp) -> None:
        marker_array = MarkerArray()

        for marker_id, point_msg in enumerate(point_msgs):
            marker_array.markers.append(
                self.build_centroid_marker(point_msg, marker_id=marker_id)
            )

        for marker_id in range(len(point_msgs), self.last_marker_count):
            delete_marker = Marker()
            delete_marker.header.stamp = stamp
            delete_marker.header.frame_id = self.world_frame
            delete_marker.ns = 'segmented_centroid'
            delete_marker.id = marker_id
            delete_marker.action = Marker.DELETE
            marker_array.markers.append(delete_marker)

        self.last_marker_count = len(point_msgs)
        self.pub_segmented_centroid_markers.publish(marker_array)

    def build_centroid_marker(self, point_msg: PointStamped, marker_id: int) -> Marker:
        marker = Marker()
        marker.header = point_msg.header
        marker.ns = 'segmented_centroid'
        marker.id = marker_id
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = point_msg.point.x
        marker.pose.position.y = point_msg.point.y
        marker.pose.position.z = point_msg.point.z
        marker.pose.orientation.w = 1.0
        marker.scale.x = self.centroid_marker_scale_m
        marker.scale.y = self.centroid_marker_scale_m
        marker.scale.z = self.centroid_marker_scale_m
        marker.color.r = 1.0
        marker.color.g = 0.2
        marker.color.b = 0.1
        marker.color.a = 0.9
        marker.lifetime = Duration(seconds=0.5).to_msg()
        return marker

    def transform_point_to_world(self, point_msg: PointStamped):
        if point_msg.header.frame_id == self.world_frame:
            return point_msg

        point_time = Time.from_msg(point_msg.header.stamp)

        try:
            can_transform = self.tf_buffer.can_transform(
                self.world_frame,
                point_msg.header.frame_id,
                point_time,
                timeout=self.tf_lookup_timeout,
            )
        except TransformException as exc:
            self.get_logger().warn(
                f'Failed checking TF {point_msg.header.frame_id} -> {self.world_frame}: {exc}',
                throttle_duration_sec=5.0,
            )
            return None

        if can_transform:
            try:
                transform = self.tf_buffer.lookup_transform(
                    self.world_frame,
                    point_msg.header.frame_id,
                    point_time,
                    timeout=self.tf_lookup_timeout,
                )
            except TransformException as exc:
                self.get_logger().warn(
                    f'No TF {point_msg.header.frame_id} -> {self.world_frame}: {exc}',
                    throttle_duration_sec=5.0,
                )
                return None
        else:
            transform = self.lookup_latest_valid_transform(point_msg, point_time)
            if transform is None:
                return None

        tx = transform.transform.translation.x
        ty = transform.transform.translation.y
        tz = transform.transform.translation.z
        qx = transform.transform.rotation.x
        qy = transform.transform.rotation.y
        qz = transform.transform.rotation.z
        qw = transform.transform.rotation.w

        px = point_msg.point.x
        py = point_msg.point.y
        pz = point_msg.point.z
        rx, ry, rz = self.rotate_vector_by_quaternion(px, py, pz, qx, qy, qz, qw)

        point_world = PointStamped()
        point_world.header.stamp = point_msg.header.stamp
        point_world.header.frame_id = self.world_frame
        point_world.point.x = float(rx + tx)
        point_world.point.y = float(ry + ty)
        point_world.point.z = float(rz + tz)
        return point_world

    def lookup_latest_valid_transform(self, point_msg: PointStamped, point_time: Time):
        if not self.use_latest_tf_fallback:
            self.get_logger().warn(
                'Skipping centroid transform because exact TF is unavailable '
                'and latest-TF fallback is disabled.',
                throttle_duration_sec=5.0,
            )
            return None

        try:
            latest_transform = self.tf_buffer.lookup_transform(
                self.world_frame,
                point_msg.header.frame_id,
                Time(),
                timeout=self.tf_lookup_timeout,
            )
        except TransformException as exc:
            self.get_logger().warn(
                f'No TF {point_msg.header.frame_id} -> {self.world_frame}: {exc}',
                throttle_duration_sec=5.0,
            )
            return None

        latest_tf_time = Time.from_msg(latest_transform.header.stamp)
        lag_ns = point_time.nanoseconds - latest_tf_time.nanoseconds

        if lag_ns < 0:
            self.get_logger().warn(
                'Skipping centroid transform because latest TF is newer than the '
                'point timestamp, which indicates a clock mismatch or out-of-order data.',
                throttle_duration_sec=5.0,
            )
            return None

        if lag_ns > self.max_tf_fallback_age_ns:
            self.get_logger().warn(
                'Skipping centroid transform because TF is too old for fallback '
                f'({lag_ns / 1e9:.3f}s > {self.max_tf_fallback_age_ns / 1e9:.3f}s).',
                throttle_duration_sec=5.0,
            )
            return None

        self.get_logger().warn(
            'Using latest available TF because exact timestamp is unavailable '
            f'(lag={lag_ns / 1e9:.3f}s).',
            throttle_duration_sec=5.0,
        )
        return latest_transform

    @staticmethod
    def rotate_vector_by_quaternion(x, y, z, qx, qy, qz, qw):
        # Quaternion to rotation matrix and apply R * p
        xx = qx * qx
        yy = qy * qy
        zz = qz * qz
        xy = qx * qy
        xz = qx * qz
        yz = qy * qz
        wx = qw * qx
        wy = qw * qy
        wz = qw * qz

        r00 = 1.0 - 2.0 * (yy + zz)
        r01 = 2.0 * (xy - wz)
        r02 = 2.0 * (xz + wy)
        r10 = 2.0 * (xy + wz)
        r11 = 1.0 - 2.0 * (xx + zz)
        r12 = 2.0 * (yz - wx)
        r20 = 2.0 * (xz - wy)
        r21 = 2.0 * (yz + wx)
        r22 = 1.0 - 2.0 * (xx + yy)

        rx = r00 * x + r01 * y + r02 * z
        ry = r10 * x + r11 * y + r12 * z
        rz = r20 * x + r21 * y + r22 * z
        return rx, ry, rz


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
