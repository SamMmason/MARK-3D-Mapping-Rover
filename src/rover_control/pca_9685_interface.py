
import rclpy
from rclpy.node import Node

from enum import Enum
from math import ceil

import board
from adafruit_motor import servo
from adafruit_pca9685 import PCA9685

from osr_interfaces.msg import CommandPWM


class ChannelType(Enum):
    SERVO = 0
    CONTINUOUS = 1
    GENERIC = 2


class PCA9685Interface(Node):

    def __init__(self):
        super().__init__(
            "pca9685_interface",
            automatically_declare_parameters_from_overrides=True
        )

        self.log = self.get_logger()

        self.pca = None
        self.i2c = None

        self.last_signal = [None] * 16
        self.servos = [None] * 16

        # Same default address as the working ServoKit script.
        self.pca_address = 0x40
        self.pwm_frequency = 50

        # Ensure only one PCA9685 node is running.
        node_names = self.get_node_names()

        matching_nodes = [
            name for name in node_names
            if name == self.get_name()
        ]

        if len(matching_nodes) > 1:
            raise RuntimeError(
                "Another PCA9685 interface is already running"
            )

        # Connect to hardware.
        self.connect_pca9685()

        # Load NASA servo configuration from YAML.
        self.channel_params = self.get_parameters_by_prefix(
            "channel_mapping"
        )

        self.params_to_dict()

        # Configure servo channels.
        self.channel_setup()

        # Subscribe to original NASA PWM command topic.
        self.cmd_pca_sub = self.create_subscription(
            CommandPWM,
            "/cmd_pwm",
            self.pca9685_cmd_cb,
            10
        )

        self.log.info(
            "PCA9685 interface initialized successfully"
        )

    # ==========================================================
    # I2C CONNECTION
    # ==========================================================

    def connect_pca9685(self):

        self.log.info(
            "Connecting to PCA9685 at I2C address 0x40"
        )

        try:
            # Uses the same default I2C pins as ServoKit.
            self.i2c = board.I2C()

            # Scan available I2C addresses.
            while not self.i2c.try_lock():
                pass

            try:
                detected = self.i2c.scan()
            finally:
                self.i2c.unlock()

            self.log.info(
                "Detected I2C addresses: "
                + str([hex(addr) for addr in detected])
            )

            if self.pca_address not in detected:
                raise RuntimeError(
                    "PCA9685 not detected at address 0x40. "
                    "Check wiring, power, and I2C configuration."
                )

            # Same I2C address as the working calibration.
            self.pca = PCA9685(
                self.i2c,
                address=self.pca_address
            )

            # Standard servo PWM frequency.
            self.pca.frequency = self.pwm_frequency

            self.log.info(
                "Successfully connected to PCA9685 at 0x40"
            )

            self.log.info(
                f"PWM frequency: {self.pwm_frequency} Hz"
            )

        except Exception as exc:
            self.log.error(
                f"PCA9685 connection failed: {exc}"
            )
            raise

    # ==========================================================
    # PARAMETER CONFIGURATION
    # ==========================================================

    def params_to_dict(self):

        map_dict = {}

        for param_key, param_obj in self.channel_params.items():

            item_id, attr = param_key.split(".", 1)

            if item_id not in map_dict:
                map_dict[item_id] = {}

            map_dict[item_id][attr] = param_obj.value

        self.channel_params = map_dict

    # ==========================================================
    # SERVO INITIALIZATION
    # ==========================================================

    def channel_setup(self):

        for name, params in self.channel_params.items():

            channel = params["channel"]

            if channel < 0 or channel > 15:
                raise ValueError(
                    f"Invalid PCA9685 channel {channel}"
                )

            self.log.info(
                f"Configuring {name} on channel {channel}"
            )

            ch_type = ChannelType(params["type"])

            if ch_type is ChannelType.GENERIC:
                continue

            actuation_range = params["actuation_range"]
            pulse_widths = params["pulse_width_range"]

            if ch_type is ChannelType.SERVO:

                self.servos[channel] = servo.Servo(
                    self.pca.channels[channel],
                    actuation_range=actuation_range,
                    min_pulse=pulse_widths[0],
                    max_pulse=pulse_widths[1]
                )

            elif ch_type is ChannelType.CONTINUOUS:

                self.servos[channel] = servo.ContinuousServo(
                    self.pca.channels[channel],
                    min_pulse=pulse_widths[0],
                    max_pulse=pulse_widths[1]
                )

            self.log.info(
                f"Servo {name} initialized successfully"
            )

    # ==========================================================
    # ROS PWM COMMAND CALLBACK
    # ==========================================================

    def pca9685_cmd_cb(self, cmd: CommandPWM):

        if self.pca is None:
            return

        channel = cmd.channel

        if channel < 0 or channel > 15:
            self.log.warning(
                f"Channel {channel} is out of range"
            )
            return

        if cmd.duty_cycle == self.last_signal[channel]:
            return

        # Servo channels.
        if self.servos[channel] is not None:

            try:
                target_servo = self.servos[channel]

                if isinstance(
                    target_servo,
                    servo.ContinuousServo
                ):
                    target_servo.throttle = float(
                        cmd.duty_cycle
                    )

                else:
                    target_servo.angle = float(
                        cmd.duty_cycle
                    )

                self.last_signal[channel] = cmd.duty_cycle

                self.log.debug(
                    f"Channel {channel} -> {cmd.duty_cycle}"
                )

            except ValueError:
                self.log.warning(
                    f"Angle {cmd.duty_cycle} out of range "
                    f"for channel {channel}"
                )

            except Exception as exc:
                self.log.error(
                    f"Servo Error: {exc}"
                )

            return

        # Generic PWM channels.
        try:
            duty_cycle = ceil(
                (cmd.duty_cycle / 100.0) * 65535
            )

            duty_cycle = max(
                0,
                min(65535, duty_cycle)
            )

            self.pca.channels[channel].duty_cycle = duty_cycle

            self.last_signal[channel] = cmd.duty_cycle

        except Exception as exc:
            self.log.error(
                f"PWM Error: {exc}"
            )

    # ==========================================================
    # CLEANUP
    # ==========================================================

    def cleanup(self):

        if self.pca is not None:
            try:
                self.pca.deinit()
            finally:
                self.pca = None

        if self.i2c is not None:
            try:
                self.i2c.deinit()
            finally:
                self.i2c = None


def main(args=None):

    rclpy.init(args=args)

    wrapper = None

    try:
        wrapper = PCA9685Interface()
        rclpy.spin(wrapper)

    except KeyboardInterrupt:
        pass

    finally:
        if wrapper is not None:
            wrapper.cleanup()
            wrapper.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
