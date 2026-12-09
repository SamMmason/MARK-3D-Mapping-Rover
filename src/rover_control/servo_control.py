
import math

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

from sensor_msgs.msg import JointState
from osr_interfaces.msg import CommandCorner, CommandPWM


RAD_TO_DEG = 180 / math.pi


class ServoWrapper(Node):
    """Interface between PCA9685 servos and higher-level rover control."""

    corner_motors = [
        'corner_right_back',
        'corner_right_front',
        'corner_left_front',
        'corner_left_back'
    ]

    def __init__(self):
        super().__init__("servo_wrapper")

        self.log = self.get_logger()
        self.log.info("Initializing corner servo controllers")

        self.declare_parameters(
            namespace='',
            parameters=[
                ('centered_pulse_widths', Parameter.Type.INTEGER_ARRAY)
            ]
        )

        self.servo_actuation_range = 300

        self.centered_pulse_widths = list(
            self.get_parameter(
                'centered_pulse_widths'
            ).value
        )

        if len(self.centered_pulse_widths) != 4:
            raise ValueError(
                "centered_pulse_widths must contain four values"
            )

        self.deg_per_sec = 200

        # Initial estimated position and goal (degrees).
        self.corner_state_goal = [(0, 0)] * 4

        self.servo_direction = -1

        self.servo_cmd_msg = CommandPWM()

        # Publishers
        self.enc_pub = self.create_publisher(
            JointState,
            "/corner_state",
            1
        )

        self.servo_pub = self.create_publisher(
            CommandPWM,
            "/cmd_pwm",
            1
        )

        # Subscriber
        self.corner_cmd_sub = self.create_subscription(
            CommandCorner,
            "/cmd_corner",
            self.corner_cmd_cb,
            1
        )

        # Encoder estimate timer
        self.enc_pub_timer_period = 0.1

        self.enc_pub_timer = self.create_timer(
            self.enc_pub_timer_period,
            self.publish_encoder_estimate
        )

        # Startup initialization timer.
        self.initialized = False

        self.startup_timer = self.create_timer(
            1.0,
            self.initialize_servos
        )

        self.log.info(
            "Waiting for PCA9685 interface before centering servos"
        )

    # ==========================================================
    # AUTOMATIC SERVO INITIALIZATION
    # ==========================================================

    def initialize_servos(self):
        """Move all four servos to calibrated center positions."""

        if self.initialized:
            return

        # Wait until PCA9685 node is subscribed to /cmd_pwm.
        if self.servo_pub.get_subscription_count() == 0:
            self.log.warning(
                "Waiting for PCA9685 interface..."
            )
            return

        self.log.info(
            "Centering all four steering servos"
        )

        for channel, angle in enumerate(
            self.centered_pulse_widths
        ):

            msg = CommandPWM()

            msg.channel = channel
            msg.duty_cycle = float(angle)

            self.servo_pub.publish(msg)

            self.log.info(
                f"Servo channel {channel} -> {angle} degrees"
            )

        self.initialized = True
        self.startup_timer.cancel()

        self.log.info(
            "Steering servo initialization complete"
        )

    # ==========================================================
    # CORNER COMMANDS
    # ==========================================================

    def corner_cmd_cb(self, cmd: CommandCorner):
        """Handle steering commands from rover controller."""

        self.log.debug(
            f"Received corner command message: {cmd}"
        )

        for ind, corner_name in enumerate(
            self.corner_motors
        ):

            angle = (
                getattr(
                    cmd,
                    corner_name[7:] + "_pos"
                ) * RAD_TO_DEG
            )

            # Update estimated steering position and goal.
            self.corner_state_goal[ind] = (
                self.corner_state_goal[ind][0],
                angle
            )

            # Convert to servo actuation angle.
            servo_angle = (
                self.centered_pulse_widths[ind]
                + self.servo_direction * angle
            )

            servo_angle = max(
                0,
                min(
                    self.servo_actuation_range,
                    servo_angle
                )
            )

            msg = CommandPWM()

            msg.channel = ind
            msg.duty_cycle = float(servo_angle)

            self.servo_pub.publish(msg)

            self.log.debug(
                f"Servo {corner_name} -> {servo_angle}"
            )

    # ==========================================================
    # ENCODER POSITION ESTIMATION
    # ==========================================================

    def publish_encoder_estimate(self):
        """Publish estimated steering angles and velocities."""

        enc_msg = JointState()

        enc_msg.header.stamp = (
            self.get_clock().now().to_msg()
        )

        for ind, motor_name in enumerate(
            self.corner_motors
        ):

            curr_angle, goal_angle = (
                self.corner_state_goal[ind]
            )

            goal_differential = goal_angle - curr_angle

            velocity = 0

            step_size = (
                self.deg_per_sec
                * self.enc_pub_timer_period
            )

            if abs(goal_differential) > step_size:

                deg_traveled = step_size

                new_angle = (
                    curr_angle
                    + math.copysign(
                        deg_traveled,
                        goal_differential
                    )
                )

                self.corner_state_goal[ind] = (
                    new_angle,
                    goal_angle
                )

                velocity = math.copysign(
                    self.deg_per_sec,
                    goal_differential
                )

            elif abs(goal_differential) != 0:

                self.corner_state_goal[ind] = (
                    goal_angle,
                    goal_angle
                )

            enc_msg.name.append(motor_name)

            enc_msg.position.append(
                self.corner_state_goal[ind][0]
                / RAD_TO_DEG
            )

            enc_msg.velocity.append(
                velocity / RAD_TO_DEG
            )

            enc_msg.effort.append(0.0)

        self.enc_pub.publish(enc_msg)


def main(args=None):
    rclpy.init(args=args)

    wrapper = None

    try:
        wrapper = ServoWrapper()
        rclpy.spin(wrapper)

    except KeyboardInterrupt:
        pass

    finally:
        if wrapper is not None:
            wrapper.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
