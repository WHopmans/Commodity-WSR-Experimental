#!/usr/bin/python3
"""Combined experiment script: drives robot in a circle while recording
aligned odometry. Start CSI capture on the Raspberry Pi's separately.

Usage (on the robot's companion PC, with ROS2 sourced):
    python3 run_experiment.py
    python3 run_experiment.py --return-to-start   # return to start position after circle

Files are saved into a date folder with auto-incrementing run numbers:
    20260218/20260218_odometry_run_1.csv

Press Ctrl+C to stop early. Odometry is saved on exit.
"""

import math
import csv
import time
import os
import sys
import threading

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from origin_msgs.msg import ControlMode
from origin_msgs.srv import SetControlMode
from origin_msgs.srv import ReturnControlMode

# EXPERIMENT PARAMETERS — adjust these before each session

LINEAR_VELOCITY = 0.05       # m/s forward speed
ANGULAR_VELOCITY = 0.25     # rad/s turning rate
CIRCLE_DURATION_NS = 27_500_000_000  # nanoseconds (27.5s ~ 1 full circle at w=0.25)
DRIVE_AWAY_DISTANCE = 0.5           # meters to drive forward before return-to-start

# ROS topics
ODOM_TOPIC = '/robot/odom'

# FILE NAMING

DATE_STR = time.strftime("%Y%m%d")


RUN_LOG = os.path.join(DATE_STR, "run_log.csv")


def get_run_number():
    """Find the next available run number for today's date folder."""
    if not os.path.exists(DATE_STR):
        os.makedirs(DATE_STR)
    i = 1
    while os.path.exists(os.path.join(
            DATE_STR, f"{DATE_STR}_odometry_run_{i}.csv")):
        i += 1
    return i


def log_run(run_number, zero_x, zero_y, zero_yaw, params):
    """Append or overwrite this run's entry in run_log.csv.

    If the run number already exists (re-run after delete), the old row
    is replaced. This ensures one row per valid run.
    """
    header = ["run", "zero_x", "zero_y", "zero_yaw_deg",
              "v_ms", "w_rads", "r_m", "timestamp"]
    row = [run_number, f"{zero_x:.4f}", f"{zero_y:.4f}",
           f"{math.degrees(zero_yaw):.1f}",
           LINEAR_VELOCITY, ANGULAR_VELOCITY,
           LINEAR_VELOCITY / ANGULAR_VELOCITY,
           time.strftime("%Y-%m-%d %H:%M:%S")]

    # Read existing rows (if any), filter out this run number
    existing = []
    if os.path.exists(RUN_LOG):
        with open(RUN_LOG, 'r') as f:
            reader = csv.reader(f)
            for i, r in enumerate(reader):
                if i == 0:
                    continue  # skip header
                if r and int(r[0]) != run_number:
                    existing.append(r)

    # Write back with this run added/replaced
    with open(RUN_LOG, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in existing:
            writer.writerow(r)
        writer.writerow(row)

# ODOMETRY RECORDER (ROS2 node)
def quaternion_to_yaw(q):
    siny_cosp = 2 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def yaw_to_quaternion(yaw):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class OdomRecorder(Node):
    def __init__(self, run_number):
        super().__init__('odom_recorder')
        self.subscription = self.create_subscription(
            Odometry, ODOM_TOPIC, self.listener_callback, 10)

        self.run_number = run_number
        self.start_x = None
        self.start_y = None
        self.start_yaw = None

        # Latest aligned position (for return-to-start)
        self._latest_x = 0.0
        self._latest_y = 0.0
        self._latest_yaw = 0.0

        self.filename = os.path.join(
            DATE_STR, f"{DATE_STR}_odometry_run_{run_number}.csv")
        self.file_handle = open(self.filename, 'w', newline='')
        self.csv_writer = csv.writer(self.file_handle)
        self.csv_writer.writerow([
            "sec", "nanosec", "frame_id", "child_frame_id",
            "pos_x", "pos_y", "pos_z",
            "quat_x", "quat_y", "quat_z", "quat_w"
        ])
        self.count = 0
        self.get_logger().info(f"Recording odometry to: {self.filename}")
        self.get_logger().info("Waiting for first message to set ZERO...")

    def listener_callback(self, msg):
        raw_x = msg.pose.pose.position.x
        raw_y = msg.pose.pose.position.y
        raw_z = msg.pose.pose.position.z
        raw_q = msg.pose.pose.orientation
        raw_yaw = quaternion_to_yaw(raw_q)

        if self.start_x is None:
            self.start_x = raw_x
            self.start_y = raw_y
            self.start_yaw = raw_yaw
            self.get_logger().info(
                f"ZERO SET: x={raw_x:.2f}, y={raw_y:.2f}, "
                f"yaw={math.degrees(raw_yaw):.1f} deg")
            log_run(self.run_number, raw_x, raw_y, raw_yaw,
                    {"v": LINEAR_VELOCITY, "w": ANGULAR_VELOCITY})

        dx = raw_x - self.start_x
        dy = raw_y - self.start_y
        cos_th = math.cos(-self.start_yaw)
        sin_th = math.sin(-self.start_yaw)

        aligned_x = dx * cos_th - dy * sin_th
        aligned_y = dx * sin_th + dy * cos_th
        aligned_z = raw_z

        aligned_yaw = raw_yaw - self.start_yaw
        aq_x, aq_y, aq_z, aq_w = yaw_to_quaternion(aligned_yaw)

        self._latest_x = aligned_x
        self._latest_y = aligned_y
        self._latest_yaw = aligned_yaw

        self.csv_writer.writerow([
            msg.header.stamp.sec, msg.header.stamp.nanosec,
            msg.header.frame_id, msg.child_frame_id,
            aligned_x, aligned_y, aligned_z,
            aq_x, aq_y, aq_z, aq_w
        ])
        self.count += 1

    def close(self):
        self.file_handle.close()
        self.get_logger().info(
            f"Odometry saved: {self.count} samples to {self.filename}")


# VELOCITY COMMANDER
NR_RETRIES = 3


class ClientService():
    def __init__(self, node, srv_type, srv_name):
        self.node = node
        self.cli = self.node.create_client(srv_type=srv_type, srv_name=srv_name)

    def make_request(self, request_msg):
        counter = 0
        while not self.cli.wait_for_service(timeout_sec=0.5) and counter < NR_RETRIES:
            self.node.get_logger().info('service not available, waiting...')
            counter += 1
        if counter == NR_RETRIES:
            self.node.get_logger().info('service not available, abort.')
            return None
        future = self.cli.call_async(request_msg)
        rclpy.spin_until_future_complete(self.node, future)
        return future.result() if hasattr(future, 'result') else None


class VelocityCommander(Node):
    """Acquires robot control via SetControlMode, publishes Twist
    to robot/cmd_vel_user, then releases control when done."""

    def __init__(self):
        super().__init__('velocity_commander')
        self.publisher = self.create_publisher(
            Twist, 'robot/cmd_vel_user', 10)
        self.msg = Twist()
        self.msg.linear.x = LINEAR_VELOCITY
        self.msg.angular.z = ANGULAR_VELOCITY

        self.request_control = ClientService(
            self, SetControlMode,
            '/robot/cmd_vel_controller/set_control_mode')
        self.release_control = ClientService(
            self, ReturnControlMode,
            '/robot/cmd_vel_controller/reset_control_mode')

    def acquire(self):
        req = SetControlMode.Request()
        req.mode.mode = ControlMode.USER
        result = self.request_control.make_request(req)
        success = result.success if result else False
        if success:
            self.get_logger().info('Obtained robot control')
        else:
            self.get_logger().error('Could NOT obtain robot control')
        return success

    def release(self):
        req = ReturnControlMode.Request()
        req.mode_from.mode = ControlMode.USER
        self.release_control.make_request(req)
        self.get_logger().info('Released robot control')

    def drive_circle(self):
        r = LINEAR_VELOCITY / ANGULAR_VELOCITY
        T = 2 * math.pi / ANGULAR_VELOCITY
        print(f"[MOTION] Circle: r={r:.3f}m, T={T:.1f}s, "
              f"duration={CIRCLE_DURATION_NS/1e9:.1f}s")

        t_start = self.get_clock().now().nanoseconds
        t_old = t_start - 100_000_000
        while True:
            t_now = self.get_clock().now().nanoseconds
            if t_now - t_start >= CIRCLE_DURATION_NS:
                break
            if t_now - t_old > 99_999_999:
                rclpy.spin_once(self, timeout_sec=0)
                self.publisher.publish(self.msg)
                t_old = t_now
        print("[MOTION] Circle complete.")

    def drive_away(self, odom_recorder, distance=DRIVE_AWAY_DISTANCE):
        """Drive straight forward by `distance` metres so the
        return-to-start controller has enough separation to engage."""
        if odom_recorder.start_x is None:
            print("[DRIVE_AWAY] No odometry yet. Skipping.")
            return

        start_x = odom_recorder._latest_x
        start_y = odom_recorder._latest_y
        speed = 0.08  # m/s – same gentle speed as return-to-start

        print(f"[DRIVE_AWAY] Driving {distance:.2f}m forward before "
              f"return-to-start...")

        rate_ns = 100_000_000  # 10 Hz
        t_old = self.get_clock().now().nanoseconds - rate_ns

        while True:
            t_now = self.get_clock().now().nanoseconds
            if t_now - t_old < rate_ns:
                continue
            t_old = t_now
            rclpy.spin_once(self, timeout_sec=0)

            dx = odom_recorder._latest_x - start_x
            dy = odom_recorder._latest_y - start_y
            travelled = math.sqrt(dx**2 + dy**2)

            if travelled >= distance:
                break

            msg = Twist()
            msg.linear.x = speed
            self.publisher.publish(msg)

        # Stop
        self.publisher.publish(Twist())
        final_dx = odom_recorder._latest_x - start_x
        final_dy = odom_recorder._latest_y - start_y
        print(f"[DRIVE_AWAY] Done (travelled "
              f"{math.sqrt(final_dx**2 + final_dy**2)*1000:.0f}mm)")

    def return_to_start(self, odom_recorder, threshold=0.015, timeout=30.0):
        """Drive back to the position recorded at the start of the run.

        Uses a rotate-then-drive approach since the Avular Origin One
        cannot strafe (linear.y has no effect). The sequence is:
          1. Rotate to face the target (0, 0)
          2. Drive forward until close
          3. Repeat 1-2 if needed (overshooting causes lateral error)
          4. Rotate back to yaw = 0

        Stops when position error < threshold (meters) or timeout.
        """
        if odom_recorder.start_x is None:
            print("[RETURN] No start position recorded. Skipping.")
            return

        print(f"[RETURN] Driving back to start "
              f"(threshold={threshold*1000:.0f}mm, timeout={timeout:.0f}s)...")

        KP_ANG = 1.5     # proportional gain for angular velocity
        MAX_LIN = 0.08    # max forward velocity (m/s)
        MAX_ANG = 0.40    # max angular velocity (rad/s)
        ANGLE_THRESHOLD = 0.10  # ~5.7 degrees: must face target before driving

        t_start = time.time()
        rate_ns = 100_000_000  # 10 Hz control loop
        t_old = self.get_clock().now().nanoseconds - rate_ns

        while time.time() - t_start < timeout:
            t_now = self.get_clock().now().nanoseconds
            if t_now - t_old < rate_ns:
                continue
            t_old = t_now

            rclpy.spin_once(self, timeout_sec=0)

            cur_x = odom_recorder._latest_x
            cur_y = odom_recorder._latest_y
            cur_yaw = odom_recorder._latest_yaw

            # Distance to origin
            dist = math.sqrt(cur_x**2 + cur_y**2)

            # Log every second
            elapsed = time.time() - t_start
            if int(elapsed * 2) != int((elapsed - 0.05) * 2):  # ~2 Hz logging
                print(f"[POS] t={elapsed:.1f}s x={cur_x:.3f} y={cur_y:.3f} "
                      f"dist={dist*1000:.0f}mm yaw={math.degrees(cur_yaw):.1f}deg")

            if dist < threshold:
                print(f"[RETURN] Reached start (error: {dist*1000:.1f}mm)")
                break

            # Angle from robot to target (0,0) in the aligned frame
            angle_to_target = math.atan2(-cur_y, -cur_x)
            angle_err = angle_to_target - cur_yaw
            angle_err = (angle_err + math.pi) % (2 * math.pi) - math.pi

            msg = Twist()

            if abs(angle_err) > ANGLE_THRESHOLD:
                # Phase A: rotate in place to face the target
                msg.angular.z = max(-MAX_ANG, min(MAX_ANG, KP_ANG * angle_err))
                msg.linear.x = 0.0
            else:
                # Phase B: drive forward (only forward, no linear.y)
                # Scale speed by distance so we slow down near the target
                msg.linear.x = min(MAX_LIN, 0.5 * dist)
                # Small angular correction while driving
                msg.angular.z = max(-MAX_ANG * 0.3,
                                    min(MAX_ANG * 0.3, KP_ANG * angle_err))

            self.publisher.publish(msg)

        # Phase C: correct yaw back to 0
        YAW_THRESHOLD = 0.01  # ~0.6 degrees
        print(f"[RETURN] Correcting heading (target yaw=0, "
              f"current yaw={math.degrees(odom_recorder._latest_yaw):.1f})...")
        t_yaw_start = time.time()
        while time.time() - t_yaw_start < 10.0:
            t_now = self.get_clock().now().nanoseconds
            if t_now - t_old < rate_ns:
                continue
            t_old = t_now
            rclpy.spin_once(self, timeout_sec=0)

            cur_yaw = odom_recorder._latest_yaw
            yaw_err = -cur_yaw
            yaw_err = (yaw_err + math.pi) % (2 * math.pi) - math.pi

            yaw_elapsed = time.time() - t_yaw_start
            if int(yaw_elapsed * 2) != int((yaw_elapsed - 0.05) * 2):
                cmd_ang = max(-MAX_ANG, min(MAX_ANG, KP_ANG * yaw_err))
                print(f"[YAW] t={yaw_elapsed:.1f}s yaw={math.degrees(cur_yaw):.1f} "
                      f"err={math.degrees(yaw_err):.1f} cmd={cmd_ang:.2f}")

            if abs(yaw_err) < YAW_THRESHOLD:
                print(f"[RETURN] Heading corrected "
                      f"(error: {math.degrees(yaw_err):.1f} deg)")
                break

            msg = Twist()
            msg.angular.z = max(-MAX_ANG, min(MAX_ANG, KP_ANG * yaw_err))
            self.publisher.publish(msg)

        # Stop
        self.publisher.publish(Twist())
        elapsed = time.time() - t_start
        final_dist = math.sqrt(odom_recorder._latest_x**2 +
                               odom_recorder._latest_y**2)
        final_yaw = math.degrees(odom_recorder._latest_yaw)
        print(f"[RETURN] Done ({elapsed:.1f}s, "
              f"pos err: {final_dist*1000:.1f}mm, "
              f"yaw err: {final_yaw:.1f} deg)")


# MAIN

def main():
    run_number = get_run_number()
    r = LINEAR_VELOCITY / ANGULAR_VELOCITY
    T = 2 * math.pi / ANGULAR_VELOCITY

    print(f"{'='*60}")
    print(f"  EXPERIMENT RUN {run_number}  |  {DATE_STR}")
    print(f"  v={LINEAR_VELOCITY} m/s  w={ANGULAR_VELOCITY} rad/s  "
          f"r={r:.3f}m  T={T:.1f}s")
    print(f"{'='*60}")
    print(f"  Start CSI capture on the RPi's before continuing!")
    print(f"{'='*60}")

    rclpy.init()
    odom_recorder = OdomRecorder(run_number)
    commander = VelocityCommander()

    executor = MultiThreadedExecutor()
    executor.add_node(odom_recorder)

    # Spin executor in background so odometry records continuously
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    return_to_start = "--return-to-start" in sys.argv

    try:
        if commander.acquire():
            print("[MAIN] Driving circle + recording odometry...")
            commander.drive_circle()

            if return_to_start:
                commander.drive_away(odom_recorder)
                commander.return_to_start(odom_recorder)

            commander.release()
        else:
            print("[MAIN] No robot control. Recording odometry only "
                  "(Ctrl+C to stop).")
            while True:
                time.sleep(1)

    except KeyboardInterrupt:
        print("\n[MAIN] Interrupted by user.")

    finally:
        print("[MAIN] Shutting down...")
        odom_recorder.close()
        executor.shutdown()
        odom_recorder.destroy_node()
        commander.destroy_node()
        rclpy.shutdown()
        print(f"[MAIN] Run {run_number} complete. "
              f"Saved to {DATE_STR}/")


if __name__ == '__main__':
    main()
