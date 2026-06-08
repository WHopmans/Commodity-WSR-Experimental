#!/usr/bin/python3
"""Drive the robot 0.5m in the +y direction (linear.y = +0.05 m/s for 10s).
The Avular Origin One has mecanum wheels and can strafe sideways.
Watch the odometry y value increase. If y decreases, the frame is inverted.

Usage: python3 test_y_direction.py
"""
import math
import time
import threading
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from origin_msgs.msg import ControlMode
from origin_msgs.srv import SetControlMode
from origin_msgs.srv import ReturnControlMode

ODOM_TOPIC = '/robot/odom'
SPEED = 0.05  # m/s
DURATION = 10  # seconds


class OdomPrinter(Node):
    def __init__(self):
        super().__init__('odom_printer')
        self.sub = self.create_subscription(Odometry, ODOM_TOPIC, self.cb, 10)
        self.x0 = None
        self.y0 = None

    def cb(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        if self.x0 is None:
            self.x0 = x
            self.y0 = y
        dx = x - self.x0
        dy = y - self.y0
        self.get_logger().info(f'dx={dx:+.4f}  dy={dy:+.4f}  (raw x={x:.3f} y={y:.3f})')


class Commander(Node):
    def __init__(self):
        super().__init__('commander')
        self.pub = self.create_publisher(Twist, 'robot/cmd_vel_user', 10)
        self.set_ctrl = self.create_client(SetControlMode,
            '/robot/cmd_vel_controller/set_control_mode')
        self.rel_ctrl = self.create_client(ReturnControlMode,
            '/robot/cmd_vel_controller/reset_control_mode')

    def acquire(self):
        req = SetControlMode.Request()
        req.mode.mode = ControlMode.USER
        self.set_ctrl.wait_for_service(timeout_sec=2.0)
        future = self.set_ctrl.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        return future.result().success if future.result() else False

    def release(self):
        req = ReturnControlMode.Request()
        req.mode_from.mode = ControlMode.USER
        self.rel_ctrl.wait_for_service(timeout_sec=2.0)
        future = self.rel_ctrl.call_async(req)
        rclpy.spin_until_future_complete(self, future)


def main():
    rclpy.init()
    odom = OdomPrinter()
    cmd = Commander()

    executor = MultiThreadedExecutor()
    executor.add_node(odom)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    print(f"\n=== TEST: +y direction (linear.y = {SPEED} m/s for {DURATION}s) ===")
    print("Watch dy: if it increases, +y = left. If dx changes instead, axes are swapped.\n")

    if cmd.acquire():
        msg = Twist()
        msg.linear.y = SPEED
        t0 = time.time()
        while time.time() - t0 < DURATION:
            cmd.pub.publish(msg)
            time.sleep(0.1)
        cmd.pub.publish(Twist())  # stop
        cmd.release()
    else:
        print("Could not acquire robot control!")

    time.sleep(1)
    executor.shutdown()
    odom.destroy_node()
    cmd.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
