import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
import math
import csv
import time
import os

# CONFIGURATION
TOPIC_NAME = '/robot/odom'
OUTPUT_FILENAME_PREFIX = 'odometry_run'

def quaternion_to_yaw(q):
    """Converts quaternion (x,y,z,w) to yaw (z-rotation) in radians."""
    siny_cosp = 2 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)

def yaw_to_quaternion(yaw):
    """Converts yaw to quaternion (x,y,z,w)."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)

class AlignedOdomRecorder(Node):
    def __init__(self):
        super().__init__('aligned_odom_recorder')
        self.subscription = self.create_subscription(
            Odometry, TOPIC_NAME, self.listener_callback, 10)
        
        # State
        self.start_x = None
        self.start_y = None
        self.start_yaw = None
        self.file_handle = None
        self.csv_writer = None
        
        #create file name and save organised
        date_str = time.strftime("%Y%m%d")
        if not os.path.exists(date_str):
            os.makedirs(date_str)
        i = 1
        while os.path.exists(os.path.join(date_str, f"{date_str}_{OUTPUT_FILENAME_PREFIX}_{i}.csv")):
            i += 1

        self.filename = os.path.join(date_str, f"{date_str}_{OUTPUT_FILENAME_PREFIX}_{i}.csv")
        
        self.file_handle = open(self.filename, 'w', newline='')
        self.csv_writer = csv.writer(self.file_handle)
        
        self.csv_writer.writerow([
            "sec", "nanosec", "frame_id", "child_frame_id", 
            "pos_x", "pos_y", "pos_z", 
            "quat_x", "quat_y", "quat_z", "quat_w"
        ])
        
        self.get_logger().info(f"Recording aligned odometry to: {self.filename}")
        self.get_logger().info("Waiting for first message to set ZERO...")

    def listener_callback(self, msg):
        #get current pose
        raw_x = msg.pose.pose.position.x
        raw_y = msg.pose.pose.position.y
        raw_z = msg.pose.pose.position.z
        raw_q = msg.pose.pose.orientation
        raw_yaw = quaternion_to_yaw(raw_q)

        # offset based on starting position
        if self.start_x is None:
            self.start_x = raw_x
            self.start_y = raw_y
            self.start_yaw = raw_yaw
            self.get_logger().info(f"ZERO SET! Start Pose: x={raw_x:.2f}, y={raw_y:.2f}, yaw={math.degrees(raw_yaw):.2f} deg")
            self.get_logger().info("Experiment coordinate system is now aligned to Robot Start Heading.")

        #transform based on starting position
        dx = raw_x - self.start_x
        dy = raw_y - self.start_y
        
        # Rotate by -start_yaw to align "Forward" with +X
        # x' = x*cos(-th) - y*sin(-th)
        # y' = x*sin(-th) + y*cos(-th)
        cos_th = math.cos(-self.start_yaw)
        sin_th = math.sin(-self.start_yaw)
        
        aligned_x = dx * cos_th - dy * sin_th
        aligned_y = dx * sin_th + dy * cos_th
        aligned_z = raw_z # Assuming flat floor
        
        #rotate Orientation
        aligned_yaw = raw_yaw - self.start_yaw
        aq_x, aq_y, aq_z, aq_w = yaw_to_quaternion(aligned_yaw)

        self.csv_writer.writerow([
            msg.header.stamp.sec,
            msg.header.stamp.nanosec,
            msg.header.frame_id,
            msg.child_frame_id,
            aligned_x,
            aligned_y,
            aligned_z,
            aq_x, aq_y, aq_z, aq_w
        ])

def main(args=None):
    rclpy.init(args=args)
    recorder = AlignedOdomRecorder()
    try:
        rclpy.spin(recorder)
    except KeyboardInterrupt:
        pass
    recorder.file_handle.close()
    recorder.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()