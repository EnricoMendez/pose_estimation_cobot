import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import cv2
import numpy as np
from cv_bridge import CvBridge, CvBridgeError


class Segmentation(Node):
    def __init__(self):
        super().__init__("segmentation")
        self.get_logger().info("segmentation initialized")

        # Create variables
        self.org_img = None
        self.bridge = CvBridge()

        # HSV ranges for red (wraps around hue 0/180)
        self.hsv_lower_bound_1 = np.array([0, 80, 40], dtype=np.uint8)
        self.hsv_upper_bound_1 = np.array([10, 255, 255], dtype=np.uint8)
        self.hsv_lower_bound_2 = np.array([170, 80, 40], dtype=np.uint8)
        self.hsv_upper_bound_2 = np.array([179, 255, 255], dtype=np.uint8)

        # Create publishers
        self.pub_segmented_img = self.create_publisher(Image, "segmented_img", 10)
        self.pub_segmented_overlay_img = self.create_publisher(
            Image, "segmented_img_overlay", 10
        )

        # Create subscribers
        self.declare_parameter("color_topic", "/camera/camera/color/image_raw")
        color_topic = str(self.get_parameter("color_topic").value)
        self.sub_img = self.create_subscription(
            Image, color_topic, self.img_callback, 10
        )

        # Timer
        self.timer_period = 0.5
        self.timer = self.create_timer(self.timer_period, self.timer_callback)

    def img_callback(self, msg):
        self.get_logger().info("Received image", once=True)
        self.org_img = msg

    def timer_callback(self):
        if self.org_img is None:
            self.get_logger().info("Image not received", throttle_duration_sec=5.0)
            return

        try:
            # Convert ROS Image to OpenCV BGR image.
            self.get_logger().info("Image received", once=True)
            bgr_img = self.bridge.imgmsg_to_cv2(self.org_img, desired_encoding="bgr8")
        except CvBridgeError as exc:
            self.get_logger().error(f"Failed to convert ROS image to cv2: {exc}")
            return

        hsv_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv_img, self.hsv_lower_bound_1, self.hsv_upper_bound_1)
        mask2 = cv2.inRange(hsv_img, self.hsv_lower_bound_2, self.hsv_upper_bound_2)
        segmentation = cv2.bitwise_or(mask1, mask2)

        # Clean small isolated noise in the mask.
        kernel = np.ones((3, 3), np.uint8)
        segmentation = cv2.morphologyEx(segmentation, cv2.MORPH_OPEN, kernel)
        segmentation = cv2.morphologyEx(segmentation, cv2.MORPH_CLOSE, kernel)

        segmented_msg = self.bridge.cv2_to_imgmsg(segmentation, encoding="mono8")
        segmented_msg.header = self.org_img.header
        self.pub_segmented_img.publish(segmented_msg)

        # Color masked image: keep original colors only in segmented pixels.
        overlay = cv2.bitwise_and(bgr_img, bgr_img, mask=segmentation)

        overlay_msg = self.bridge.cv2_to_imgmsg(overlay, encoding="bgr8")
        overlay_msg.header = self.org_img.header
        self.pub_segmented_overlay_img.publish(overlay_msg)

def main(args=None):
    # Required lines for any node
    rclpy.init(args=args)
    node = Segmentation()
    rclpy.spin(node)
    # Optional but good practices
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
