#!/usr/bin/env python3
"""OSR joystick + ZED depth avoidance and track-return maneuver.

Automatic path: left -> diagonal until view clear -> another 0.75 m diagonal
-> right to original heading -> straight 1 m -> right -> diagonal until original track -> left to
original heading -> manual control.

Experimental: image-space clear corridors do NOT verify the swept path.
"""
import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Joy, Image, Imu
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool, Float32


class ControlNode(Node):
    def __init__(self):
        super().__init__('control')

        # Existing ZED/depth settings
        self.declare_parameter('depth_topic', '/zed/zed_node/depth/depth_registered')
        self.declare_parameter('imu_topic', '/zed/zed_node/imu/data')
        self.declare_parameter('odom_topic', '/zed/zed_node/odom')
        self.declare_parameter('safety_enabled', True)
        self.declare_parameter('turn_distance_m', 1.25)
        self.declare_parameter('stop_distance_m', 0.8)
        self.declare_parameter('blocked_fraction', 0.08)
        self.declare_parameter('min_valid_fraction', 0.10)
        self.declare_parameter('roi_width_fraction', 0.40)
        self.declare_parameter('roi_height_fraction', 0.20)
        self.declare_parameter('depth_timeout_s', 0.5)

        # Original joystick mapping
        self.declare_parameter('enable_button', 0)
        self.declare_parameter('linear_axis', 1)
        self.declare_parameter('steering_axis', 0)
        self.declare_parameter('rotate_axis', 3)
        self.declare_parameter('linear_scale', -0.4)
        self.declare_parameter('angular_scale', -1.25)
        self.declare_parameter('rotate_scale', 0.25)
        self.declare_parameter('deadzone', 0.05)
        self.declare_parameter('joy_timeout_s', 0.5)

        # Existing avoidance settings
        self.declare_parameter('auto_turn_enabled', True)
        self.declare_parameter('clearance_distance_m', 1.5)
        self.declare_parameter('corridor_width_m', 0.65)
        self.declare_parameter('camera_hfov_deg', 100.0)
        self.declare_parameter('turn_margin_deg', 5.0)
        self.declare_parameter('min_turn_deg', 15.0)
        self.declare_parameter('max_turn_deg', 60.0)
        self.declare_parameter('auto_forward_speed', 0.5)
        self.declare_parameter('auto_steering', 0.62)
        self.declare_parameter('turn_command_sign', 1.0)
        self.declare_parameter('imu_yaw_sign', 1.0)
        self.declare_parameter('imu_timeout_s', 0.5)
        self.declare_parameter('turn_timeout_s', 10.0)
        self.declare_parameter('turn_tolerance_deg', 3.0)
        self.declare_parameter('corridor_blocked_fraction', 0.05)
        self.declare_parameter('corridor_min_valid_fraction', 0.70)
        self.declare_parameter('clear_frames_required', 3)

        # New: return-to-track settings
        self.declare_parameter('pre_straighten_distance_m', 2)
        self.declare_parameter('post_clear_distance_m', 1.0)
        self.declare_parameter('odom_timeout_s', 0.5)
        self.declare_parameter('track_tolerance_m', 0.10)
        self.declare_parameter('max_diagonal_distance_m', 4.0)
        self.declare_parameter('max_auto_duration_s', 40.0)

        self.joy = None
        self.joy_time = None
        self.depth_time = None
        self.imu_time = None
        self.odom_time = None
        self.depth_valid = False
        self.obstacle_blocked = False
        self.stop_blocked = False
        self.nearest_distance = float('nan')
        self.clear_count = 0
        self.last_log = 0.0
        self.was_blocked = False
        self.suggested_turn_deg = None
        self.current_yaw = None
        self.last_yaw = None
        self.turn_progress = 0.0
        self.turn_target = 0.0
        self.turn_start = None
        self.position = None
        self.odom_yaw = None
        self.odom_frame = None
        self.start_position = None
        self.start_heading = None
        self.segment_position = None
        self.lateral_at_return = None
        self.avoid_angle = 0.0
        self.auto_start = None
        self.phase = 'manual'
        self.turn_latched = False

        self.create_subscription(Joy, '/joy', self.joy_callback, qos_profile_sensor_data)
        self.create_subscription(Image, self.param('depth_topic'), self.depth_callback, qos_profile_sensor_data)
        self.create_subscription(Imu, self.param('imu_topic'), self.imu_callback, qos_profile_sensor_data)
        self.create_subscription(Odometry, self.param('odom_topic'), self.odom_callback, qos_profile_sensor_data)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel_intuitive', 10)
        self.blocked_pub = self.create_publisher(Bool, '/zed_obstacle_blocked', 10)
        self.distance_pub = self.create_publisher(Float32, '/zed_nearest_m', 10)
        self.create_timer(0.01, self.control_loop)
        self.get_logger().info('OSR joystick + ZED bypass controller started')

    def param(self, key):
        return self.get_parameter(key).value

    @staticmethod
    def axis(msg, index):
        return float(msg.axes[index]) if 0 <= index < len(msg.axes) else 0.0

    @staticmethod
    def button(msg, index):
        return bool(msg.buttons[index]) if 0 <= index < len(msg.buttons) else False

    @staticmethod
    def wrap(angle):
        return math.atan2(math.sin(angle), math.cos(angle))

    @staticmethod
    def yaw_of(q):
        norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
        if not math.isfinite(norm) or norm < 1e-8:
            return None
        x, y, z, w = q.x/norm, q.y/norm, q.z/norm, q.w/norm
        yaw = math.atan2(2.0*(w*z + x*y), 1.0-2.0*(y*y + z*z))
        return yaw if math.isfinite(yaw) else None

    def fresh(self, timestamp, timeout):
        return timestamp is not None and time.monotonic()-timestamp <= float(self.param(timeout))

    def depth_fresh(self):
        return self.depth_valid and self.fresh(self.depth_time, 'depth_timeout_s')

    def imu_fresh(self):
        return self.current_yaw is not None and self.fresh(self.imu_time, 'imu_timeout_s')

    def odom_fresh(self):
        return self.position is not None and self.odom_yaw is not None and self.fresh(self.odom_time, 'odom_timeout_s')

    def joy_callback(self, msg):
        self.joy = msg
        self.joy_time = time.monotonic()

    def odom_callback(self, msg):
        frame = msg.header.frame_id
        if self.phase != 'manual' and self.odom_frame is not None and frame != self.odom_frame:
            self.abort('Odometry frame changed')
            return
        p = msg.pose.pose.position
        yaw = self.yaw_of(msg.pose.pose.orientation)
        if not (math.isfinite(p.x) and math.isfinite(p.y)) or yaw is None:
            return
        self.position = (float(p.x), float(p.y))
        self.odom_yaw = yaw
        self.odom_frame = frame
        self.odom_time = time.monotonic()

    def imu_callback(self, msg):
        if msg.orientation_covariance[0] == -1:
            return
        yaw = self.yaw_of(msg.orientation)
        if yaw is None:
            return
        if self.phase in ('avoid_left', 'straighten', 'return_right', 'final_left') and self.last_yaw is not None:
            delta = self.wrap(yaw-self.last_yaw)
            if abs(delta) > math.radians(30):
                self.abort('IMU orientation jumped')
            else:
                self.turn_progress += delta * float(self.param('imu_yaw_sign'))
        self.last_yaw = yaw
        self.current_yaw = yaw
        self.imu_time = time.monotonic()

    def find_left_opening(self, depth):
        # Preserve existing image-based left-corridor search.
        h, w = depth.shape
        fov = float(self.param('camera_hfov_deg'))
        if fov <= 0.0:
            return None
        clearance = max(0.2, float(self.param('clearance_distance_m')))
        width = max(0.1, float(self.param('corridor_width_m')))
        required = 2.0*math.atan(width/(2.0*clearance))
        px = max(4, int(w*required/math.radians(fov)))
        rh = max(0.05, min(1.0, float(self.param('roi_height_fraction'))))
        band = depth[int(h*(1-rh)/2):int(h*(1+rh)/2), :]
        for center in np.linspace(int(w*.40), int(w*.12), 12):
            x0 = int(center)-px//2
            x1 = x0+px
            if x0 < 0 or x1 > w:
                continue
            region = band[:, x0:x1]
            if region.size == 0:
                continue
            valid = np.isfinite(region) & (region > .15)
            if np.mean(valid) < float(self.param('corridor_min_valid_fraction')):
                continue
            if np.mean(region[valid] < clearance) > float(self.param('corridor_blocked_fraction')):
                continue
            angle = ((w/2.0-int(center))/w)*fov+float(self.param('turn_margin_deg'))
            angle = max(float(self.param('min_turn_deg')), angle)
            if angle <= float(self.param('max_turn_deg')):
                return angle
        return None

    def depth_callback(self, msg):
        self.depth_time = time.monotonic()
        self.depth_valid = False
        self.obstacle_blocked = False
        self.stop_blocked = False
        self.suggested_turn_deg = None
        if msg.encoding != '32FC1' or msg.width <= 0 or msg.height <= 0:
            return
        try:
            if msg.step < msg.width*4:
                return
            buf = np.frombuffer(msg.data, dtype=np.uint8)
            if buf.size < msg.height*msg.step:
                return
            rows = buf[:msg.height*msg.step].reshape(msg.height, msg.step)
            raw = np.ascontiguousarray(rows[:, :msg.width*4])
            depth = raw.view('>f4' if msg.is_bigendian else '<f4').reshape(msg.height, msg.width)
            h, w = depth.shape
            rw = max(.05, min(1.0, float(self.param('roi_width_fraction'))))
            rh = max(.05, min(1.0, float(self.param('roi_height_fraction'))))
            roi = depth[int(h*(1-rh)/2):int(h*(1+rh)/2), int(w*(1-rw)/2):int(w*(1+rw)/2)]
            if roi.size == 0:
                return
            valid = np.isfinite(roi) & (roi > .15)
            if np.mean(valid) < float(self.param('min_valid_fraction')):
                return
            readings = roi[valid]
            turn_mask = readings < float(self.param('turn_distance_m'))
            stop_mask = readings < float(self.param('stop_distance_m'))
            fraction = float(self.param('blocked_fraction'))
            self.obstacle_blocked = float(np.mean(turn_mask)) >= fraction
            self.stop_blocked = float(np.mean(stop_mask)) >= fraction
            self.nearest_distance = float(np.percentile(readings, 10))
            self.depth_valid = True
            self.blocked_pub.publish(Bool(data=self.obstacle_blocked))
            self.distance_pub.publish(Float32(data=self.nearest_distance))
            now = time.monotonic()
            if self.obstacle_blocked:
                if not self.was_blocked or now-self.last_log > 1.0:
                    distance = float(np.median(readings[turn_mask]))
                    self.get_logger().warn(
                        f'OBSTACLE | {distance:.2f} m | turn={self.param("turn_distance_m"):.2f} m | '
                        f'stop={self.param("stop_distance_m"):.2f} m'
                    )
                    self.last_log = now
                if self.phase == 'manual' and not self.turn_latched:
                    self.suggested_turn_deg = self.find_left_opening(depth)
            elif self.was_blocked:
                self.get_logger().info('FORWARD PATH CLEAR')
            self.was_blocked = self.obstacle_blocked
            self.clear_count = 0 if self.obstacle_blocked else self.clear_count+1
        except (ValueError, TypeError, ZeroDivisionError) as exc:
            self.get_logger().warn(f'Depth processing error: {exc}', throttle_duration_sec=5.0)

    def lateral(self):
        # Signed displacement perpendicular to ORIGINAL heading.
        dx = self.position[0]-self.start_position[0]
        dy = self.position[1]-self.start_position[1]
        return -math.sin(self.start_heading)*dx + math.cos(self.start_heading)*dy

    def distance_from_segment_start(self):
        return math.hypot(self.position[0]-self.segment_position[0],
                          self.position[1]-self.segment_position[1])

    def start_heading_turn(self, phase, signed_degrees):
        self.phase = phase
        self.turn_target = math.radians(signed_degrees)
        self.turn_progress = 0.0
        self.last_yaw = self.current_yaw
        self.turn_start = time.monotonic()
        self.get_logger().info(f'{phase.upper()} | requested {signed_degrees:+.1f} deg')

    def begin_avoidance(self, angle_deg):
        if not (self.imu_fresh() and self.odom_fresh() and self.depth_fresh()) or self.stop_blocked:
            self.get_logger().warn('Cannot start bypass: IMU/odometry/depth missing or stop range reached')
            self.turn_latched = True
            return
        self.avoid_angle = angle_deg*1.70
        self.start_position = self.position
        self.start_heading = self.odom_yaw
        self.auto_start = time.monotonic()
        self.turn_latched = True
        self.clear_count = 0
        self.get_logger().warn(f'AUTO BYPASS START | first LEFT turn {self.avoid_angle:.1f} deg')
        self.start_heading_turn('avoid_left', +self.avoid_angle)

    def abort(self, reason):
        if self.phase != 'manual':
            self.get_logger().warn(f'AUTO BYPASS ABORTED | {reason} | returning to joystick')
        self.phase = 'manual'
        self.turn_latched = True
        self.auto_start = None

    def finish_bypass(self):
        self.get_logger().info(
            f'BYPASS COMPLETE | lateral offset {self.lateral():+.2f} m | '
            'original heading restored; returning joystick control'
        )
        self.phase = 'manual'
        self.turn_latched = True
        self.auto_start = None

    def forward_command(self):
        cmd = Twist()
        cmd.linear.x = abs(float(self.param('auto_forward_speed')))
        return cmd

    def autonomous_command(self):
        cmd = Twist()
        if self.phase == 'manual':
            return cmd
        if not (self.depth_fresh() and self.imu_fresh() and self.odom_fresh()):
            self.abort('Depth, IMU or odometry timed out')
            return cmd
        if self.stop_blocked:
            self.abort('Hard-stop distance reached')
            return cmd
        if time.monotonic()-self.auto_start > float(self.param('max_auto_duration_s')):
            self.abort('Overall maneuver timeout')
            return cmd

        turn_phases = ('avoid_left', 'straighten', 'return_right', 'final_left')
        if self.phase in turn_phases:
            if time.monotonic()-self.turn_start > float(self.param('turn_timeout_s')):
                self.abort('Turning timeout')
                return cmd
            remaining = self.turn_target-self.turn_progress
            if abs(remaining) <= math.radians(float(self.param('turn_tolerance_deg'))):
                if self.phase == 'avoid_left':
                    self.phase = 'move_until_clear'
                    self.clear_count = 0
                    self.segment_position = self.position
                    self.get_logger().info('LEFT TURN COMPLETE | moving diagonally until forward view clears')
                elif self.phase == 'straighten':
                    self.phase = 'forward_one_meter'
                    self.segment_position = self.position
                    self.get_logger().info('ORIGINAL HEADING RESTORED | driving forward 1.00 m')
                elif self.phase == 'return_right':
                    self.phase = 'return_diagonal'
                    self.segment_position = self.position
                    self.lateral_at_return = self.lateral()
                    self.get_logger().info(
                        f'RETURN TURN COMPLETE | offset {self.lateral_at_return:+.2f} m | '
                        'driving diagonally toward original track'
                    )
                elif self.phase == 'final_left':
                    self.finish_bypass()
                return cmd

            cmd.linear.x = abs(float(self.param('auto_forward_speed')))
            steer = abs(float(self.param('auto_steering')))
            if abs(remaining) < math.radians(12):
                steer *= .5
            cmd.angular.z = steer * float(self.param('turn_command_sign')) * (1.0 if remaining > 0 else -1.0)
            cmd.angular.y = 0.0
            return cmd

        if self.phase == 'move_until_clear':
            required = max(1, int(self.param('clear_frames_required')))
            if self.clear_count >= required:
                self.phase = 'move_past_object'
                self.segment_position = self.position
                self.get_logger().info(
                    f'OBJECT NO LONGER DETECTED AHEAD | continue at left heading for '
                    f'{float(self.param("pre_straighten_distance_m")):.2f} m before straightening'
                )
                return cmd
            if self.distance_from_segment_start() > float(self.param('max_diagonal_distance_m')):
                self.abort('Object never cleared within diagonal-distance limit')
                return cmd
            return self.forward_command()

        if self.phase == 'move_past_object':
            traveled = self.distance_from_segment_start()
            if traveled >= float(self.param('pre_straighten_distance_m')):
                self.get_logger().info(
                    f'EXTRA DIAGONAL COMPLETE | traveled {traveled:.2f} m | '
                    'straightening to original heading'
                )
                self.start_heading_turn('straighten', -self.avoid_angle)
                return cmd
            return self.forward_command()

        if self.phase == 'forward_one_meter':
            traveled = self.distance_from_segment_start()
            if traveled >= float(self.param('post_clear_distance_m')):
                self.get_logger().info(f'STRAIGHT SEGMENT COMPLETE | traveled {traveled:.2f} m | turning right')
                self.start_heading_turn('return_right', -self.avoid_angle)
                return cmd
            return self.forward_command()

        if self.phase == 'return_diagonal':
            offset = self.lateral()
            tol = float(self.param('track_tolerance_m'))
            # The original track must be approached from the initial offset's side.
            if abs(offset) <= tol or (self.lateral_at_return > 0 and offset <= 0) or (self.lateral_at_return < 0 and offset >= 0):
                self.get_logger().info(f'ORIGINAL TRACK REACHED | lateral error {offset:+.2f} m | final left turn')
                self.start_heading_turn('final_left', +self.avoid_angle)
                return cmd
            if self.distance_from_segment_start() > float(self.param('max_diagonal_distance_m')):
                self.abort('Could not reach original track within distance limit')
                return cmd
            return self.forward_command()

        self.abort('Unknown maneuver phase')
        return cmd

    def control_loop(self):
        cmd = Twist()
        if self.joy is None or not self.fresh(self.joy_time, 'joy_timeout_s'):
            self.abort('Joystick timeout') if self.phase != 'manual' else None
            self.cmd_pub.publish(cmd)
            return
        enable = int(self.param('enable_button'))
        if enable >= 0 and not self.button(self.joy, enable):
            if self.phase != 'manual':
                self.abort('Enable button released')
            self.turn_latched = False
            self.cmd_pub.publish(cmd)
            return

        linear = self.axis(self.joy, int(self.param('linear_axis')))
        steering = self.axis(self.joy, int(self.param('steering_axis')))
        rotate = self.axis(self.joy, int(self.param('rotate_axis')))
        dz = float(self.param('deadzone'))
        linear = 0.0 if abs(linear) < dz else linear
        steering = 0.0 if abs(steering) < dz else steering
        rotate = 0.0 if abs(rotate) < dz else rotate
        cmd.linear.x = linear * float(self.param('linear_scale'))
        cmd.angular.z = steering * float(self.param('angular_scale'))
        cmd.angular.y = rotate * float(self.param('rotate_scale'))

        if self.phase != 'manual':
            if not bool(self.param('safety_enabled')):
                self.abort('Safety disabled')
                self.cmd_pub.publish(Twist())
            else:
                self.cmd_pub.publish(self.autonomous_command())
            return

        if cmd.linear.x <= 0.0:
            self.turn_latched = False

        if bool(self.param('safety_enabled')):
            if not self.depth_fresh():
                if cmd.linear.x > 0:
                    cmd.linear.x = 0.0
            elif self.stop_blocked:
                if cmd.linear.x > 0:
                    cmd.linear.x = 0.0
            elif cmd.linear.x > 0 and self.obstacle_blocked:
                if bool(self.param('auto_turn_enabled')) and not self.turn_latched:
                    self.turn_latched = True
                    if self.suggested_turn_deg is not None:
                        self.begin_avoidance(self.suggested_turn_deg)
                        if self.phase != 'manual':
                            self.cmd_pub.publish(self.autonomous_command())
                            return
                    else:
                        self.get_logger().warn('NO CLEAR LEFT PATH FOUND | joystick retained')
        self.cmd_pub.publish(cmd)

    def stop(self):
        self.cmd_pub.publish(Twist())


def main():
    rclpy.init()
    node = ControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
