import rclpy
from geometry_msgs.msg import PoseArray
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image


class ObjectPoseEstimator(Node):
    def __init__(self):
        super().__init__("object_pose_estimator")

        self.declare_parameter("color_topic", "/camera/camera/color/image_rect_raw")
        self.declare_parameter(
            "depth_topic", "/camera/camera/aligned_depth_to_color/image_raw"
        )
        self.declare_parameter("camera_info_topic", "/camera/camera/color/camera_info")
        self.declare_parameter("output_topic", "/estimated_object_poses")
        self.declare_parameter("output_frame_id", "camera_color_optical_frame")

        self.color_topic = str(self.get_parameter("color_topic").value)
        self.depth_topic = str(self.get_parameter("depth_topic").value)
        self.camera_info_topic = str(self.get_parameter("camera_info_topic").value)
        self.output_topic = str(self.get_parameter("output_topic").value)
        self.output_frame_id = str(self.get_parameter("output_frame_id").value)

        self.latest_color = None
        self.latest_depth = None
        self.latest_camera_info = None

        self.sub_color = self.create_subscription(
            Image, self.color_topic, self.color_callback, 10
        )
        self.sub_depth = self.create_subscription(
            Image, self.depth_topic, self.depth_callback, 10
        )
        self.sub_camera_info = self.create_subscription(
            CameraInfo, self.camera_info_topic, self.camera_info_callback, 10
        )
        self.pub_poses = self.create_publisher(PoseArray, self.output_topic, 10)
        self.timer = self.create_timer(0.2, self.timer_callback)

        self.get_logger().info(
            f"object_pose_estimator started | color={self.color_topic} depth={self.depth_topic}"
        )

    def color_callback(self, msg: Image):
        self.latest_color = msg

    def depth_callback(self, msg: Image):
        self.latest_depth = msg

    def camera_info_callback(self, msg: CameraInfo):
        self.latest_camera_info = msg

    def timer_callback(self):
        if self.latest_color is None or self.latest_depth is None or self.latest_camera_info is None:
            return

        # Placeholder output while detection/3D projection pipeline is implemented.
        out = PoseArray()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self.output_frame_id
        self.pub_poses.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = ObjectPoseEstimator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
