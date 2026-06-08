import math
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

class CirclePublisher(Node):
    def __init__(self):
        super().__init__('circle_velocity_publisher')
        self.pub = self.create_publisher(Twist, '/velocity_commands', 10)
        self.timer = self.create_timer(0.05, self.timer_callback)  # 10 Hz

        # Circle parameters
        self.radius = 0.25    # meters (25 cm diameter)
        self.omega = 0.25     # rad/s angular speed

        self.start_time = time.time()

    def timer_callback(self):
        t = time.time() - self.start_time

        msg = Twist()
        msg.linear.x = -self.radius * self.omega 
        msg.linear.y =  0.0
        msg.linear.z = self.omega
        self.pub.publish(msg)

        self.get_logger().info(
            f"Publishing circle: vx={msg.linear.x:.3f}, vy={msg.linear.y:.3f}"
        )

def main(args=None):
    rclpy.init(args=args)
    node = CirclePublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
