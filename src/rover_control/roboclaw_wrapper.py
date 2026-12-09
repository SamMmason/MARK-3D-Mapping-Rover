
import math
import glob
from collections import defaultdict

import rclpy
from rclpy.duration import Duration
from rclpy.parameter import Parameter
from rclpy.node import Node
from rcl_interfaces.msg import SetParametersResult

from osr_control.roboclaw import Roboclaw

from sensor_msgs.msg import JointState
from osr_interfaces.msg import CommandDrive, Status


class UsbRoboclawRouter:
    """Route commands to the correct RoboClaw USB connection."""

    def __init__(self, connections):
        self.connections = connections

    def __getattr__(self, method_name):
        def dispatch(address, *args, **kwargs):
            controller = self.connections[int(address)]
            return getattr(controller, method_name)(
                address, *args, **kwargs
            )

        return dispatch

    def close(self):
        for controller in self.connections.values():
            port = getattr(controller, "_port", None)

            if port is not None:
                try:
                    port.close()
                except Exception:
                    pass


class RoboclawWrapper(Node):
    """Interface between RoboClaw motor drivers and rover code."""

    def __init__(self):
        super().__init__("roboclaw_wrapper")

        self.log = self.get_logger()
        self.log.info("Initializing motor controllers")

        self.rc = None
        self.err = [None] * 3
        self.address = []
        self.current_enc_vals = None
        self.drive_cmd_buffer = None
        self.duty_mode = False

        self.add_on_set_parameters_callback(
            self.parameters_callback
        )

        parameters = [
            ('baud_rate', Parameter.Type.INTEGER),
            ('device', Parameter.Type.STRING),
            ('addresses', Parameter.Type.INTEGER_ARRAY),
            ('drive_acceleration_factor', Parameter.Type.DOUBLE),
            ('corner_acceleration_factor', Parameter.Type.DOUBLE),
            ('velocity_timeout', Parameter.Type.DOUBLE),
            ('duty_mode', Parameter.Type.BOOL),
            ('velocity_qpps_to_duty_factor', Parameter.Type.INTEGER),
        ]

        self.motor_names = [
            "drive_left_front",
            "drive_left_middle",
            "drive_left_back",
            "drive_right_front",
            "drive_right_middle",
            "drive_right_back",
        ]

        for name in self.motor_names:
            parameters.extend([
                (
                    f'roboclaw_mapping.{name}.address',
                    Parameter.Type.INTEGER
                ),
                (
                    f'roboclaw_mapping.{name}.channel',
                    Parameter.Type.STRING
                ),
                (
                    f'roboclaw_mapping.{name}.ticks_per_rev',
                    Parameter.Type.INTEGER
                ),
                (
                    f'roboclaw_mapping.{name}.gear_ratio',
                    Parameter.Type.DOUBLE
                ),
            ])

        self.declare_parameters(
            namespace='',
            parameters=parameters
        )

        # Load original motor mappings from YAML.
        self.roboclaw_mapping = defaultdict(dict)

        for name in self.motor_names:
            prefix = f'roboclaw_mapping.{name}'

            for field in [
                "address",
                "channel",
                "ticks_per_rev",
                "gear_ratio"
            ]:
                self.roboclaw_mapping[name][field] = (
                    self.get_parameter(
                        f'{prefix}.{field}'
                    ).value
                )

        self.encoder_limits = {}

        # Connect to all USB RoboClaws.
        self.establish_roboclaw_connections()

        # Stop motors before initialization.
        self.stop_motors()

        # Initialize encoders.
        self.setup_encoders()

        # No NVM read/write commands.
        # These caused USB disconnections during startup.

        accel_max = 2**15 - 1

        self.roboclaw_overflow = accel_max

        accel_rate = self.get_parameter(
            'drive_acceleration_factor'
        ).value

        self.drive_accel = int(
            accel_max * accel_rate
        )

        self.velocity_timeout = Duration(
            seconds=self.get_parameter(
                'velocity_timeout'
            ).value
        )

        self.velocity_qpps_to_duty_factor = (
            self.get_parameter(
                'velocity_qpps_to_duty_factor'
            ).value
        )

        self.duty_mode = self.get_parameter(
            'duty_mode'
        ).value

        self.log.info(
            f"Duty mode is "
            f"{'enabled' if self.duty_mode else 'disabled'}"
        )

        self.time_last_cmd = self.get_clock().now()

        self.stop_motors()

        # ROS publishers and subscribers.
        self.drive_cmd_sub = self.create_subscription(
            CommandDrive,
            "/cmd_drive",
            self.drive_cmd_cb,
            1
        )

        self.enc_pub = self.create_publisher(
            JointState,
            "/drive_state",
            1
        )

        self.status_pub = self.create_publisher(
            Status,
            "/status",
            1
        )

        self.status = Status()

        self.idle_ramp = False
        self.idle = False

        self.fast_timer = self.create_timer(
            0.125,
            self.fast_update
        )

        self.slow_timer = self.create_timer(
            3.0,
            self.slow_update
        )

        self.log.info(
            "RoboClaw wrapper initialized successfully"
        )

    # ==========================================================
    # PARAMETERS
    # ==========================================================

    def parameters_callback(self, params):

        for param in params:

            if param.value is None:
                continue

            if param.name == "duty_mode":

                self.duty_mode = param.value

                self.log.info(
                    f"Duty mode is "
                    f"{'enabled' if param.value else 'disabled'}"
                )

        return SetParametersResult(
            successful=True,
            reason="OK"
        )

    # ==========================================================
    # USB CONNECTION
    # ==========================================================

    def establish_roboclaw_connections(self):
        """Automatically discover RoboClaws over USB."""

        baud_rate = self.get_parameter(
            'baud_rate'
        ).value

        addresses = list(
            self.get_parameter('addresses').value
        )

        self.address = addresses

        ports = sorted(
            glob.glob('/dev/ttyACM*')
        )

        if not ports:
            raise RuntimeError(
                "No USB RoboClaws found on /dev/ttyACM*"
            )

        self.log.info(
            f"Searching USB ports: {ports}"
        )

        connections = {}

        try:
            for port in ports:

                rc = Roboclaw(
                    port,
                    baud_rate
                )

                try:
                    if rc.Open() != 1:

                        self.log.warning(
                            f"Unable to open USB port {port}"
                        )

                        continue

                    found_address = None

                    for address in addresses:

                        if address in connections:
                            continue

                        try:
                            response = rc.ReadVersion(
                                address
                            )

                            if response and response[0]:

                                found_address = address

                                self.log.info(
                                    f"RoboClaw {address} -> "
                                    f"{port}: {response[1]}"
                                )

                                break

                        except Exception as exc:

                            self.log.warning(
                                f"Probe failed at {port}, "
                                f"address {address}: {exc}"
                            )

                    if found_address is not None:

                        connections[found_address] = rc

                    else:

                        self.log.warning(
                            f"No expected RoboClaw on {port}"
                        )

                        handle = getattr(
                            rc, "_port", None
                        )

                        if handle is not None:
                            handle.close()

                except Exception:

                    handle = getattr(
                        rc, "_port", None
                    )

                    if handle is not None:
                        handle.close()

                    raise

            missing = set(addresses) - set(connections)

            if missing:

                raise RuntimeError(
                    f"Missing RoboClaw addresses: "
                    f"{sorted(missing)}"
                )

            self.rc = UsbRoboclawRouter(
                connections
            )

            self.log.info(
                "Successfully connected to all "
                "RoboClaws over USB"
            )

        except Exception:

            for rc in connections.values():

                handle = getattr(
                    rc, "_port", None
                )

                if handle is not None:
                    handle.close()

            raise

    # ==========================================================
    # MAIN UPDATE LOOPS
    # ==========================================================

    def fast_update(self):
        """Send commands, publish encoders, enforce timeout."""

        now = self.get_clock().now()

        if self.drive_cmd_buffer:

            self.send_drive_buffer_velocity(
                self.drive_cmd_buffer
            )

            self.drive_cmd_buffer = None
            self.idle_ramp = False
            self.idle = False
            self.time_last_cmd = now

        try:

            self.read_encoder_values()

            self.enc_pub.publish(
                self.current_enc_vals
            )

        except AssertionError as exc:

            self.log.warning(
                "Failed to read encoder values"
            )

            self.log.warning(
                str(exc)
            )

        if not self.idle and (
            now - self.time_last_cmd
            > self.velocity_timeout
        ):

            if not self.idle_ramp:

                self.log.debug(
                    "Idling: ramping velocity to zero"
                )

                self.idle_ramp = True

                self.send_drive_buffer_velocity(
                    CommandDrive()
                )

            else:

                self.log.debug(
                    "Idling: full stopping motors"
                )

                self.stop_motors()

                self.idle = True

            self.time_last_cmd = now

    def slow_update(self):
        """Read battery, temperature, current, and errors."""

        self.status.battery = self.read_battery()

        self.status.temp = self.read_temperatures()

        self.status.current = self.read_currents()

        self.status.error_status = self.read_errors()

        self.status_pub.publish(
            self.status
        )

    # ==========================================================
    # ENCODERS
    # ==========================================================

    def setup_encoders(self):
        """Initialize encoder limits and reset encoders."""

        for motor_name, properties in (
            self.roboclaw_mapping.items()
        ):

            self.encoder_limits[motor_name] = (
                None,
                None
            )

            self.rc.ResetEncoders(
                properties["address"]
            )

    def read_encoder_values(self):
        """Collect motor position, speed, and current."""

        enc_msg = JointState()

        enc_msg.header.stamp = (
            self.get_clock().now().to_msg()
        )

        for motor_name, properties in (
            self.roboclaw_mapping.items()
        ):

            address = properties["address"]
            channel = properties["channel"]

            enc_msg.name.append(
                motor_name
            )

            position = self.read_encoder_position(
                address,
                channel
            )

            velocity = self.read_encoder_velocity(
                address,
                channel
            )

            current = self.read_encoder_current(
                address,
                channel
            )

            enc_msg.position.append(
                self.tick2position(
                    position,
                    self.encoder_limits[motor_name][0],
                    self.encoder_limits[motor_name][1],
                    properties["ticks_per_rev"],
                    properties["gear_ratio"]
                )
            )

            enc_msg.velocity.append(
                self.qpps2velocity(
                    velocity,
                    properties["ticks_per_rev"],
                    properties["gear_ratio"]
                )
            )

            enc_msg.effort.append(
                current
            )

        self.current_enc_vals = enc_msg

    def read_encoder_position(self, address, channel):

        if channel == "M1":

            val = self.rc.ReadEncM1(
                address
            )

        elif channel == "M2":

            val = self.rc.ReadEncM2(
                address
            )

        else:

            raise AttributeError(
                f"Unknown motor channel {channel}"
            )

        assert val[0] == 1

        return val[1]

    def read_encoder_velocity(self, address, channel):

        if channel == "M1":

            val = self.rc.ReadSpeedM1(
                address
            )

        elif channel == "M2":

            val = self.rc.ReadSpeedM2(
                address
            )

        else:

            raise AttributeError(
                f"Unknown motor channel {channel}"
            )

        assert val[0] == 1

        return val[1]

    def read_encoder_current(self, address, channel):

        result = self.rc.ReadCurrents(
            address
        )

        assert result[0] == 1

        if channel == "M1":
            return result[1]

        elif channel == "M2":
            return result[2]

        else:
            raise AttributeError(
                f"Unknown motor channel {channel}"
            )

    def read_encoder_limits(self, address, channel):

        if channel == "M1":

            result = self.rc.ReadM1PositionPID(
                address
            )

        elif channel == "M2":

            result = self.rc.ReadM2PositionPID(
                address
            )

        else:

            raise AttributeError(
                f"Unknown motor channel {channel}"
            )

        assert result[0] == 1

        return result[-2], result[-1]

    # ==========================================================
    # DRIVE COMMANDS
    # ==========================================================

    def drive_cmd_cb(self, cmd):
        """Buffer incoming CommandDrive messages."""

        self.log.debug(
            f"Drive command callback received: {cmd}"
        )

        self.drive_cmd_buffer = cmd

    def send_drive_buffer_velocity(self, cmd):
        """Send velocity commands to all six motors."""

        commands = [
            (
                "drive_left_front",
                -cmd.left_front_vel
            ),
            (
                "drive_left_middle",
                cmd.left_middle_vel
            ),
            (
                "drive_left_back",
                cmd.left_back_vel
            ),
            (
                "drive_right_back",
                -cmd.right_back_vel
            ),
            (
                "drive_right_middle",
                cmd.right_middle_vel
            ),
            (
                "drive_right_front",
                -cmd.right_front_vel
            ),
        ]

        for motor_name, velocity in commands:

            props = self.roboclaw_mapping[
                motor_name
            ]

            target_qpps = self.velocity2qpps(
                velocity,
                props["ticks_per_rev"],
                props["gear_ratio"]
            )

            self.send_velocity_cmd(
                props["address"],
                props["channel"],
                target_qpps
            )

    def send_velocity_cmd(
        self,
        address,
        channel,
        target_qpps
    ):
        """Send motor command using duty or speed mode."""

        if self.duty_mode:

            target_qpps *= (
                self.velocity_qpps_to_duty_factor
            )

        target_qpps = max(
            -self.roboclaw_overflow,
            min(
                self.roboclaw_overflow,
                target_qpps
            )
        )

        if channel == "M1":

            if self.duty_mode:

                return self.rc.DutyAccelM1(
                    address,
                    self.drive_accel,
                    target_qpps
                )

            else:

                return self.rc.SpeedAccelM1(
                    address,
                    self.drive_accel,
                    target_qpps
                )

        elif channel == "M2":

            if self.duty_mode:

                return self.rc.DutyAccelM2(
                    address,
                    self.drive_accel,
                    target_qpps
                )

            else:

                return self.rc.SpeedAccelM2(
                    address,
                    self.drive_accel,
                    target_qpps
                )

        else:

            raise AttributeError(
                f"Unknown motor channel {channel}"
            )

    def stop_motors(self):
        """Stop both channels of every RoboClaw."""

        if self.rc is None:
            return

        for address in self.address:

            self.rc.DutyM1(
                address,
                0
            )

            self.rc.DutyM2(
                address,
                0
            )

    # ==========================================================
    # CONVERSIONS
    # ==========================================================

    def tick2position(
        self,
        tick,
        enc_min,
        enc_max,
        ticks_per_rev,
        gear_ratio
    ):

        ticks_per_rad = (
            ticks_per_rev / (2 * math.pi)
        )

        if enc_min is None or enc_max is None:

            return tick / ticks_per_rad

        mid = enc_min + (
            enc_max - enc_min
        ) / 2

        return (
            (tick - mid)
            / ticks_per_rad
            * gear_ratio
        )

    def position2tick(
        self,
        position,
        enc_min,
        enc_max,
        ticks_per_rev,
        gear_ratio
    ):

        ticks_per_rad = (
            ticks_per_rev / (2 * math.pi)
        )

        if enc_min is None or enc_max is None:

            return position * ticks_per_rad

        mid = enc_min + (
            enc_max - enc_min
        ) / 2

        tick = int(
            mid
            + position
            * ticks_per_rad
            / gear_ratio
        )

        return max(
            enc_min,
            min(enc_max, tick)
        )

    def qpps2velocity(
        self,
        qpps,
        ticks_per_rev,
        gear_ratio
    ):

        return (
            qpps * 2 * math.pi
            / (gear_ratio * ticks_per_rev)
        )

    def velocity2qpps(
        self,
        velocity,
        ticks_per_rev,
        gear_ratio
    ):

        return int(
            velocity
            * gear_ratio
            * ticks_per_rev
            / (2 * math.pi)
        )

    # ==========================================================
    # STATUS READINGS
    # ==========================================================

    def read_battery(self):
        """Read main battery voltage from first controller."""

        return (
            self.rc.ReadMainBatteryVoltage(
                self.address[0]
            )[1] / 10.0
        )

    def read_temperatures(self):

        temp = [None] * len(self.address)

        for i, address in enumerate(
            self.address
        ):

            temp[i] = (
                self.rc.ReadTemp(address)[1]
                / 10.0
            )

        return temp

    def read_currents(self):

        currents = [
            None
        ] * (len(self.address) * 2)

        for i, address in enumerate(
            self.address
        ):

            currs = self.rc.ReadCurrents(
                address
            )

            currents[2 * i] = (
                currs[1] / 100.0
            )

            currents[2 * i + 1] = (
                currs[2] / 100.0
            )

        return currents

    def read_errors(self):
        """Read error status of each controller."""

        err = ['0'] * len(self.address)

        for i, address in enumerate(
            self.address
        ):

            err_int = self.rc.ReadError(
                address
            )[1]

            if err_int != 0:

                err[i] = str(
                    hex(err_int)
                )

                err_string, has_error = (
                    self.decode_error(err_int)
                )

                if has_error:

                    self.log.error(
                        f"Motor controller {address} "
                        f"reported error code "
                        f"{err[i]}, {err_string}"
                    )

                else:

                    self.log.warning(
                        f"Motor controller {address} "
                        f"reported warning code "
                        f"{err[i]}, {err_string}"
                    )

        return err

    def decode_error(self, err_int):
        """Decode RoboClaw error and warning flags."""

        err_string = ""
        is_error = False

        errors = [
            (0x000001, "E-stop", False),
            (0x000002, "Temperature Error", True),
            (0x000004, "Temperature 2 Error", True),
            (0x000008, "Main Voltage High Error", True),
            (0x000010, "Logic Voltage High Error", True),
            (0x000020, "Logic Voltage Low Error", True),
            (0x000040, "M1 Driver Fault", True),
            (0x000080, "M2 Driver Fault", True),
            (0x000100, "M1 Speed Error", True),
            (0x000200, "M2 Speed Error", True),
            (0x000400, "M1 Position Error", True),
            (0x000800, "M2 Position Error", True),
            (0x001000, "M1 Current Error", True),
            (0x002000, "M2 Current Error", True),
        ]

        warnings = [
            (0x010000, "M1 Over-Current Warning"),
            (0x020000, "M2 Over-Current Warning"),
            (0x040000, "Main Voltage High Warning"),
            (0x080000, "Main Voltage Low Warning"),
            (0x100000, "Temperature Warning"),
            (0x200000, "Temperature 2 Warning"),
            (0x400000, "S4 Signal Triggered"),
            (0x800000, "S5 Signal Triggered"),
            (0x01000000, "Speed Error Limit Warning"),
            (0x02000000, "Position Error Limit Warning"),
        ]

        for mask, description, is_fault in errors:

            if err_int & mask:

                err_string += (
                    "\n" + description
                )

                if is_fault:
                    is_error = True

        for mask, description in warnings:

            if err_int & mask:

                err_string += (
                    "\n" + description
                )

        return err_string, is_error


def main(args=None):

    rclpy.init(args=args)

    wrapper = None

    try:

        wrapper = RoboclawWrapper()

        rclpy.spin(wrapper)

    except KeyboardInterrupt:
        pass

    finally:

        if wrapper is not None:

            try:
                wrapper.stop_motors()

            except Exception as exc:
                wrapper.get_logger().error(
                    f"Failed to stop motors: {exc}"
                )

            finally:

                if wrapper.rc is not None:
                    wrapper.rc.close()

                wrapper.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
