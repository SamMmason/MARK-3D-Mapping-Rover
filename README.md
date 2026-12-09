# MARK: 3D Mapping Rover on an NVIDIA Jetson

**MARK is a NASA JPL Open Source Rover with an NVIDIA Jetson Orin Nano and a ZED 2i stereo camera. It drives the halls of UVM's Votey Hall and builds a colored 3D point cloud map of the floor, entirely on board.**

<table align="center">
  <tr>
    <td align="center"><img src="docs/media/hallway_drive.gif" alt="MARK driving down a Votey Hall hallway and turning a corner" width="230"></td>
    <td align="center"><img src="docs/media/map_topdown_final.png" alt="Top-down view of the final Votey 3rd floor map" width="560"></td>
  </tr>
</table>
<p align="center"><em>Left: MARK driving a Votey Hall hallway (final rover, Dec 2026). Right: top-down view of the final IMU-corrected map of the Votey 3rd floor loop (44.4 M points).</em></p>

Developed by Ellison Fortin, Owen Schulz, Tyler Meadows, and Sam Mason as the final project for
ME/EE 5990: Edge AI and Robotics, University of Vermont, Fall 2026.
Instructor: Dr. Alireza Fath.

### Team & Contributions

| Member | Main role | Contributions |
|---|---|---|
| **Sam Mason** | Mapping software & ROS 2 integration | ZED mapper nodes (`lean_mapper.py`, `mapper_final.py`), data logging, launch setup, repository and documentation |
| **Owen Schulz** | Hardware & system integration | Jetson and ZED 2i mounting, power and wiring, motor controller replacement, system architecture |
| **Tyler Meadows** | Localization & drift correction | Drift study (9 methods), IMU high-pass heading correction, loop closure, teleop driving during runs |
| **Ellison Fortin** | Testing, evaluation & demo | Hallway test runs, results vs. Milestone 1 goals, demo videos, lessons learned |

---

## Table of Contents

1. [Overview & Motivation](#1-overview--motivation)
2. [Demo](#2-demo)
3. [System Architecture](#3-system-architecture)
4. [Hardware](#4-hardware)
5. [Software & Libraries](#5-software--libraries)
6. [Installation](#6-installation)
7. [Usage / How to Run](#7-usage--how-to-run)
8. [Technical Approach](#8-technical-approach)
9. [Results & Evaluation](#9-results--evaluation)
10. [Limitations, Ethics & Future Work](#10-limitations-ethics--future-work)
11. [Repository Structure](#11-repository-structure)
12. [Acknowledgments & References](#12-acknowledgments--references)
13. [AI-Use Disclosure](#13-ai-use-disclosure)
14. [License](#14-license)

---

## 1. Overview & Motivation

**The problem.** Buildings change, but floor plans and maps don't keep up. Facilities teams, inspectors, construction progress tracking, digital twins, and indoor robots all need a current 3D picture of a space. We set out to build an up-to-date 3D map of a real space, the Votey Hall 3rd floor hallway loop, with a mobile robot.

**Why edge AI.** MARK builds the map on board, on the Jetson, in real time. Stereo depth, visual-inertial pose tracking and point cloud fusion all run on the Jetson's GPU, with no cloud connection and no laptop tethered to the robot.

**Key features**

- Real-time stereo depth and visual-inertial pose from a ZED 2i, accelerated with CUDA on a Jetson Orin Nano
- ROS 2 mapper node that places every point cloud using the camera pose at its exact timestamp and writes a colored `.ply` map
- Gamepad teleop of a 6-wheel rocker-bogie rover with corner steering, plus ZED depth collision avoidance (stops at 0.5 m)
- IMU high-pass heading correction and loop closure that turn a twisted, drifting map into a clean rectangular loop
- A study of 9 drift-correction methods on real hallway data

**Course modules integrated**

| Module | How it is used in MARK |
|---|---|
| **M1: Introduction to Edge AI (GPU / CUDA)** | ZED SDK stereo depth and tracking run on the Jetson GPU with CUDA; NumPy-vectorized voxel filtering on board |
| **M2: Vision DNNs** | ZED neural stereo depth produces the dense depth and point clouds the map is built from |
| **M3: Diversity, Ethics & Security** | Privacy of people captured in hallway imagery, operator-held enable button and obstacle stop (Section 10) |
| **M4: Autonomous Robotics** | ROS 2 nodes for teleop, rover kinematics, motor and servo control, TF-based mapping, depth-based collision avoidance |

---

## 2. Demo

| Milestone 3 mapping run on the Jetson | Reviewing the saved point cloud |
|---|---|
| <img src="docs/media/m3_mapping_run.gif" alt="MARK mapping the Votey hallway at Milestone 3" width="260"> | <img src="docs/media/m3_pointcloud_review.gif" alt="Saved point cloud opened on a laptop" width="260"> |
| *MARK drives the Votey hallway while the Jetson runs the ZED node and our mapper (Milestone 3, before the drift fixes).* | *At the end of the run the saved `.ply` map is opened on a laptop. The loop is twisted here because this run used ZED pose only.* |

**Full demo video:** [MARK final hallway drive (MP4, 15 s)](docs/media/hallway_drive.mp4)

---

## 3. System Architecture

![System architecture](docs/media/system_architecture.png)
*Figure: Data flow on MARK. Top: the mapping pipeline (sensor → ZED SDK depth and pose on the GPU → mapper → 3D map). Bottom: the driving pipeline (gamepad → control with depth-based collision avoidance → rover kinematics → motors and servos). Everything runs on the Jetson Orin Nano.*

![ROS 2 node graph](docs/media/rqt_graph.png)
*Figure: MARK's live ROS 2 node graph (`rqt_graph`, Nov 18 2026).*

### ROS 2 nodes and topics

| Node | Source | Subscribes | Publishes / provides |
|---|---|---|---|
| `zed_node` | `zed_wrapper` (Stereolabs) | camera over USB 3 | `/zed/zed_node/point_cloud/cloud_registered`, `/zed/zed_node/depth/depth_registered`, `/zed/zed_node/imu/data`, `/zed/zed_node/odom`, `/zed/zed_node/pose`, TF `map → odom → camera` |
| `lean_mapper` | [`src/mapping/lean_mapper.py`](src/mapping/lean_mapper.py) | `/zed/zed_node/point_cloud/cloud_registered`, TF | `lean_map_<timestamp>.ply` |
| `zed_mapper` | [`src/mapping/mapper_final.py`](src/mapping/mapper_final.py) | point cloud, ZED odom, pose, IMU, `/osr/odom`, camera info, TF | `live_map.ply`, CSV logs, services `~/save`, `~/close_loop` |
| `joy_node` | `joy` | gamepad | `/joy` |
| `control` | [`src/rover_control/control.py`](src/rover_control/control.py) | `/joy`, ZED depth, IMU, odom | `/cmd_vel_intuitive`, `/zed_obstacle_blocked`, `/zed_nearest_m` |
| `rover` | [`src/rover_control/rover.py`](src/rover_control/rover.py) | `/cmd_vel`, `/cmd_vel_intuitive`, `/drive_state`, `/corner_state` | `/cmd_drive`, `/cmd_corner`, `/turning_radius` |
| `roboclaw_wrapper` | [`src/rover_control/roboclaw_wrapper.py`](src/rover_control/roboclaw_wrapper.py) | `/cmd_drive` | `/drive_state`, `/status` |
| `servo_wrapper` | [`src/rover_control/servo_control.py`](src/rover_control/servo_control.py) | `/cmd_corner` | `/cmd_pwm`, `/corner_state` |
| `pca9685_interface` | [`src/rover_control/pca_9685_interface.py`](src/rover_control/pca_9685_interface.py) | `/cmd_pwm` | PWM to the 4 corner servos |

---

## 4. Hardware

| Top view | Front view | ZED 2i close-up |
|---|---|---|
| <img src="docs/media/mark_top_view.jpg" width="260" alt="MARK from above"> | <img src="docs/media/mark_front_view.jpg" width="260" alt="MARK from the front"> | <img src="docs/media/mark_zed_closeup.jpg" width="260" alt="ZED 2i camera on MARK"> |
| *Jetson Orin Nano (board with fan) and power wiring.* | *ZED 2i stereo camera above the motor control boards.* | *ZED 2i stereo camera with built-in IMU.* |

<p align="center"><img src="docs/media/mark_angled.jpg" width="520" alt="MARK, angled view"><br><em>MARK, the group's NASA JPL Open Source Rover prototype.</em></p>

### Bill of materials

| Part | Qty | Purpose |
|---|---|---|
| NVIDIA Jetson Orin Nano 8 GB Developer Kit (course kit) | 1 | On-board compute: ZED SDK, mapping, all ROS 2 nodes |
| Stereolabs ZED 2i stereo camera (built-in IMU) | 1 | Depth, point clouds, visual-inertial pose, IMU |
| NASA JPL Open Source Rover chassis (rocker-bogie, 6 wheels) | 1 | Existing prototype base ("MARK") |
| Drive motors with encoders | 6 | Wheel drive |
| Corner steering servos | 4 | Corner steering |
| RoboClaw motor controllers (USB) | 3 | Drive motor control (replaced Nov 18 2026 after failures) |
| PCA9685 16-channel PWM driver (I2C) | 1 | Steering servo control |
| Xbox wireless gamepad | 1 | Teleop; MARK only moves while **A** is held |
| Rover battery pack and power distribution | 1 | Power for motors and Jetson |
| Unitree 3D LiDAR | 1 | Tested at Milestone 2 for a live occupancy grid; not used in the final system |

**Wiring notes.** The Jetson replaced the Raspberry Pi in the stock OSR design, so it talks to the RoboClaws over USB serial and to the PCA9685 over I2C (Jetson 40-pin header). The ZED 2i connects to a USB 3 port. Follow the OSR electrical guide for motor, servo and battery wiring.

**CAD and build files.** MARK uses the stock NASA JPL Open Source Rover mechanical design; all CAD, the full parts list and build instructions are in the [open-source-rover repository](https://github.com/nasa-jpl/open-source-rover) and its [documentation](https://open-source-rover.readthedocs.io/). We did not design custom printed parts.

---

## 5. Software & Libraries

| Library / Framework | Version | Purpose in this project |
|---|---|---|
| JetPack (L4T) | 6.x (L4T R36) | Jetson OS, CUDA, cuDNN, TensorRT |
| Ubuntu | 22.04 LTS | Operating system (from JetPack) |
| CUDA | 12.x (from JetPack) | GPU acceleration for the ZED SDK |
| Python | 3.10 | All of our nodes |
| ROS 2 | Humble | Node communication, TF, launch |
| ZED SDK | 4.x (for JetPack 6) | Stereo depth, positional tracking, point clouds, IMU |
| `zed_wrapper` (zed-ros2-wrapper) | matching the ZED SDK | Publishes ZED data as ROS 2 topics and TF |
| `osr_control`, `osr_bringup`, `osr_interfaces` (osr-rover-code) | ROS 2 branch | Rover kinematics, RoboClaw and servo drivers, config files |
| `joy` | Humble | Gamepad input |
| `tf2_ros` | Humble | Camera pose at each cloud timestamp |
| NumPy | ≥ 1.21 | Point cloud unpacking, transforms, voxel filtering |
| SciPy | ≥ 1.8 | Rotations in the full mapper |
| pyserial | ≥ 3.5 | RoboClaw USB serial |
| adafruit-circuitpython-pca9685, -motor, Blinka | ≥ 3.4 / ≥ 8.0 | PCA9685 servo driver over I2C |
| CloudCompare | 2.13 | Viewing and inspecting `.ply` maps (laptop) |

Python packages are listed in [`requirements.txt`](requirements.txt). ROS 2 packages come from apt (Section 6).

---

## 6. Installation

These steps go from a freshly flashed Jetson Orin Nano (JetPack 6) to a ready MARK workspace.

**1. Install ROS 2 Humble**

```bash
sudo apt update && sudo apt install -y software-properties-common curl
sudo add-apt-repository universe
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null
sudo apt update
sudo apt install -y ros-humble-ros-base ros-humble-joy ros-humble-tf2-ros ros-humble-rqt-graph python3-colcon-common-extensions python3-rosdep python3-pip
echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc && source ~/.bashrc
```

**2. Install the ZED SDK and ROS 2 wrapper**

Download the ZED SDK for your JetPack version from the [Stereolabs download page](https://www.stereolabs.com/developers/release), then:

```bash
chmod +x ZED_SDK_Tegra_*.zstd.run
./ZED_SDK_Tegra_*.zstd.run -- silent
mkdir -p ~/osr_ws/src && cd ~/osr_ws/src
git clone --recursive https://github.com/stereolabs/zed-ros2-wrapper.git
```

**3. Get the OSR rover code and this repository**

```bash
cd ~/osr_ws/src
git clone https://github.com/nasa-jpl/osr-rover-code.git
git clone https://github.com/SamMmason/MARK-3D-Mapping-Rover.git
```

**4. Drop in MARK's modified rover nodes and launch file**

```bash
OSR=~/osr_ws/src/osr-rover-code/ROS
cp ~/osr_ws/src/MARK-3D-Mapping-Rover/src/rover_control/*.py $OSR/osr_control/osr_control/
cp ~/osr_ws/src/MARK-3D-Mapping-Rover/launch/lab4_osr.launch.py $OSR/osr_bringup/launch/
```

The launch file runs `control.py` from `~/osr_ws/src/osr-rover-code/ROS/osr_control/osr_control/control.py`, so keep that path.

**5. Python dependencies and build**

```bash
cd ~/osr_ws
pip3 install -r src/MARK-3D-Mapping-Rover/requirements.txt
sudo rosdep init 2>/dev/null; rosdep update
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
echo "source ~/osr_ws/install/setup.bash" >> ~/.bashrc && source ~/.bashrc
```

> **Note:** For the mapping part, running `colcon build` from the [`zed_mapper/`](zed_mapper/) package root works fine. After sourcing `install/setup.bash`, start the mappers with `ros2 run zed_mapper lean_mapper` or `ros2 run zed_mapper mapper`.

**6. Hardware permissions (RoboClaw USB and I2C)**

```bash
sudo usermod -aG dialout,i2c $USER   # log out and back in afterwards
```

**Model weights and datasets.** None to download. Depth and tracking come from the ZED SDK's built-in models, which it installs and optimizes for the Jetson the first time the camera starts (this first start can take several minutes). There is no training dataset. Our final map is included in [`maps/`](maps/) at two resolutions: [`votey3_loop_5cm.ply`](maps/votey3_loop_5cm.ply) (2.2 M points, 33 MB) and a quick-look [`votey3_loop_15cm.ply`](maps/votey3_loop_15cm.ply) (139 k points, 2 MB). The original 44.4 M point map (636 MB) is over GitHub's 100 MB file limit and is available from the team on request.

---

## 7. Usage / How to Run

Open three terminals on the Jetson (SSH works). In each one, `source ~/osr_ws/install/setup.bash` first.

**Terminal 1: rover, ZED camera and teleop (one command)**

```bash
ros2 launch osr_bringup lab4_osr.launch.py
```

This starts the ZED 2i, `joy_node`, the RoboClaw and servo drivers, rover kinematics and the `control` node with collision avoidance. Hold **A** on the gamepad and use the sticks to drive. Useful overrides: `stop_distance_m:=0.5`, `linear_scale:=0.4`.

**Terminal 2: mapper (pick one)**

```bash
# Lean mapper: one binary PLY, no raw logs (used for the final demo)
python3 ~/osr_ws/src/MARK-3D-Mapping-Rover/src/mapping/lean_mapper.py \
  --ros-args -p save_dir:=~/maps -p voxel_size:=0.05 -p max_rate_hz:=8.0

# Full mapper: PLY plus IMU, odometry and pose CSVs for offline drift correction
python3 ~/osr_ws/src/MARK-3D-Mapping-Rover/src/mapping/mapper_final.py \
  --ros-args -p save_dir:=~/maps
```

Expected output (lean mapper; the status line repeats every 5 s, numbers are an example):

```text
[INFO] [lean_mapper]: Writing only /home/jetson/maps/lean_map_2026-12-05_14-02-11_123456.ply; Ctrl+C finalizes it.
[INFO] [lean_mapper]: Scans 412 | points 3,918,220 | dropped 3 | rate-skipped 820 | queued 1
```

**Terminal 3 (optional, full mapper only): close the loop when MARK is back at the start**

```bash
ros2 service call /zed_mapper/close_loop std_srvs/srv/Trigger
```

**Stopping safely.** Release **A** and MARK stops immediately. Press **Ctrl+C** in the mapper terminal first and wait for `Saved ...` (lean) or `Recording saved: ...` (full) before closing it, then **Ctrl+C** the launch. In an emergency, cut rover power with the kill switch.

**Viewing the map.** Copy the `.ply` to a laptop and open it in [CloudCompare](https://www.cloudcompare.org/). Try it with our final map, [`maps/votey3_loop_5cm.ply`](maps/votey3_loop_5cm.ply).

### Troubleshooting / known issues

| Symptom | Fix |
|---|---|
| `Cannot find control.py` at launch | Copy `src/rover_control/control.py` to the path in Installation step 4 |
| Mapper logs many `dropped` scans | Lower `max_rate_hz`, raise `image_stride`, or use the lean mapper |
| Full mapper shows multi-second IMU gaps | Known issue: large file writes stall callbacks. Use the lean mapper for live runs |
| Map loop twisted or folded | ZED-only pose drift. Record with `mapper_final.py` and apply the IMU heading correction and loop closure |
| RoboClaw not found | Check `ls /dev/ttyACM*`, the `dialout` group, and `roboclaw_params.yaml` |
| MARK does not move | Hold **A**; check `/zed_obstacle_blocked` is `false` (something closer than the stop distance) |

---

## 8. Technical Approach

### Perception: depth and pose on the Jetson

The "AI model" in MARK is the ZED SDK's stereo depth and visual-inertial positional tracking, running on the Jetson's GPU with CUDA. We use the ZED's built-in, pretrained models as provided; we did not train a model, so there is no dataset, labeling or train/test split. The ZED SDK optimizes its models for the Jetson on first run. The ZED node publishes a registered RGB point cloud, a depth image, IMU data and the camera's pose as TF.

| ZED point cloud in CloudCompare | LiDAR height map at Milestone 2 |
|---|---|
| ![ZED point cloud](docs/media/zed_pointcloud_cloudcompare.jpg) | ![LiDAR height map](docs/media/lidar_heightmap_m2.jpg) |
| *ZED 2i point cloud map viewed in CloudCompare.* | *Unitree LiDAR height map in RViz2 (Milestone 2): a live 800 × 800 occupancy grid at 0.05 m cells (40 m × 40 m).* |

### Mapping node

For every point cloud the mapper:

1. Rate-limits incoming clouds and keeps a short queue so it never blocks the sensor callbacks.
2. Looks up the TF transform `map ← camera` at the cloud's **exact timestamp**, so each cloud is placed where the camera was when it was captured.
3. Unpacks XYZ and RGB with zero-copy NumPy views (every 2nd pixel), and keeps points 0.3 m to 5 m from the camera, where stereo depth is most reliable.
4. Transforms the points into the map frame and thins them to 5 cm voxels.
5. Appends them to a binary PLY whose header is updated every few seconds, so a crash still leaves a readable map.

Our first mapper processed only 19 % of point clouds at about 1 Hz, so we wrote `lean_mapper.py`: one output file, no raw logging, 5 cm voxels. `mapper_final.py` keeps the full recording (IMU, odometry, pose and per-scan trajectory CSVs) for offline drift correction.

### Driving and collision avoidance

Teleop runs through the OSR rover kinematics (corner steering and per-wheel speeds). Our `control` node replaces `teleop_twist_joy`: it only passes commands while **A** is held, reads the ZED depth image in a central region of interest, and blocks forward motion when an obstacle is closer than 0.5 m. An experimental mode steers left around an obstacle and returns to the original heading (ZED IMU) and track (ZED odometry).

### The drift problem and how we fixed it

MARK's position came only from the ZED's visual tracking. In long, repetitive hallways with 90° corners and people walking by, that tracking drifts, and the loop folds over itself. We tested nine approaches on the same hallway recording:

| Method | What it does | Result |
|---|---|---|
| ZED native pose | Camera tracks its own position | Baseline: good walls, loop drifts |
| Moving average | Smooths the recorded path | Smoother, drift unchanged |
| Plane correction | Snaps walls, floor and ceiling to planes | Better walls, global error stays |
| ORB-SLAM3 | Different stereo visual SLAM | Less accurate, too slow on the Jetson |
| Pose graph + ICP | Re-aligns every scan after the run | Better surfaces, loop still open |
| IMU heading | Gyro for turning, ZED for distance | Reduced sudden heading jumps |
| IMU filters | High-pass, low-pass, sigmoid on the gyro | **High-pass (0.000059 Hz) best on our run** |
| IMU + ZED fusion | Weighted blend of both sources | Mixed, no consistent gain |
| Loop closure | Spreads the end-to-start error back over the path | **Loop closes**, needs a known return |

Lining up walls locally did not fix the loop; the rotation estimate was the real problem. Our fix has two steps:

1. **Correct the heading.** Take the ZED gyro's yaw rate, high-pass filter it at 0.000059 Hz to remove slow gyro drift, integrate it to get MARK's heading, and rotate each ZED translation step by that heading. The ZED measures distance well; the gyro measures turning well.
2. **Close the loop.** When MARK is back at its start, measure the remaining position and heading gap and spread it back over the path in proportion to distance traveled, then rebuild the map.

Both steps are built into `mapper_final.py` (`imu_highpass_hz`, `~/close_loop`). The final map was produced by applying them to the Dec 5 recording after the run.

### Design decisions and alternatives

- **ZED 2i over the 3D LiDAR** for the final map: colored, dense clouds and built-in GPU tracking; the LiDAR occupancy grid was proven at Milestone 2.
- **Jetson instead of a Raspberry Pi 5** for motor control, so one computer runs everything.
- **ORB-SLAM3 rejected**: less accurate than ZED tracking on our data and too heavy for the Orin Nano alongside the ZED SDK.
- **Reinforcement learning dropped at Milestone 3** after the motor controllers failed for weeks; that time went into map accuracy.

---

## 9. Results & Evaluation

![Before and after drift correction](docs/media/drift_before_after.jpg)
*Figure: The same Votey hallway loop (Dec 5 2026). Left: raw ZED pose, where corners bend and the loop folds over. Right: with the IMU high-pass heading correction, the corners are square and the loop is a clean rectangle.*

### Against our Milestone 1 success criteria

| Goal from the proposal | Result |
|---|---|
| ZED 2i streaming on the Jetson, talking to MARK | ✅ Met (Milestone 2) |
| Live occupancy grid mapping | ✅ Met (Milestone 2, LiDAR, 800 × 800 cells at 5 cm) |
| Export and view a 3D map file | ✅ Met (Milestones 2 and 3) |
| Map the Votey 3rd floor loop | ✅ Met (Dec 5 run; clean loop after offline correction) |
| Reinforcement learning on MARK | ❌ Dropped at Milestone 3 |

### Key numbers

| Metric | Value |
|---|---|
| Points in the final IMU-filtered map (Dec 5) | **44.4 million** |
| Area covered by the final map | **≈ 52 m × 31 m** |
| Start-to-end gap after loop closure (offline) | **0 m** |
| Point clouds processed by the first mapper | 19 % at ≈ 1 Hz (motivated the lean mapper) |
| Collision avoidance stop distance | 0.5 m |
| Map voxel size / depth range | 5 cm / 0.3 m to 5 m |

The heading correction and loop closure were evaluated on one recorded hallway run, processed after the run. The 0 m gap is by construction of loop closure; the honest measure of improvement is the before/after geometry above (square corners, no fold-over).

---

## 10. Limitations, Ethics & Future Work

**Where it fails.** Blank walls, glass, people walking by and low light all confuse camera tracking. The gyro filter cutoff was tuned on one recording, and loop closure needs to be told that MARK is back at the start. The full live mapper lost IMU data (multi-second gaps) as its files grew, likely from rewriting large PLY files during recording, so live demos used the lean mapper. Collision avoidance only looks at a forward region of the depth image and does not check the swept path.

**Privacy (Module 3).** The camera records people in hallways. In a real deployment we would blur faces (as in our Lab 6 redaction work), keep only the geometry, and not store raw images. Point colors can still capture posters or screens, so maps of occupied buildings should be reviewed before sharing.

**Safety.** MARK only drives while a person holds **A**, drives at limited speed, stops itself near obstacles detected by the ZED, and has a power kill switch.

**Bias.** There is no learned model of our own, but the ZED's tracking and depth work best in well-lit, textured spaces; performance in dim or featureless buildings will be worse.

**Next steps.** Automatic loop closure that checks the geometry itself (e.g. RTAB-Map), wheel encoder and IMU fusion from the start, mapping in its own thread so sensors never stall, mapping on CUDA, and Nav2 autonomous navigation on the finished map.

---

## 11. Repository Structure

```text
MARK-3D-Mapping-Rover/
├── README.md
├── LICENSE                     # Apache 2.0
├── requirements.txt            # Python dependencies
├── .gitignore
├── src/
│   ├── mapping/
│   │   ├── lean_mapper.py      # Lightweight live mapper: one PLY, 5 cm voxels
│   │   └── mapper_final.py     # Full recorder + IMU-filtered live map + loop closure service
│   └── rover_control/          # Modified NASA JPL OSR nodes (go in osr_control)
│       ├── control.py          # Gamepad teleop + ZED depth collision avoidance
│       ├── rover.py            # Rover kinematics (corner steering, wheel speeds)
│       ├── roboclaw_wrapper.py # RoboClaw motor controller driver
│       ├── servo_control.py    # Corner servo controller
│       └── pca_9685_interface.py # PCA9685 PWM driver
├── launch/
│   └── lab4_osr.launch.py      # One command: ZED + joy + motors + servos + control
├── zed_mapper/                 # ROS 2 package: mapper + lean_mapper nodes, ORB-SLAM3 SVO tests, recorded maps (Git LFS)
├── maps/
│   ├── votey3_loop_5cm.ply     # Final Votey 3rd floor map, 5 cm voxels (2.2 M points)
│   └── votey3_loop_15cm.ply    # Quick-look version, 15 cm voxels
└── docs/
    ├── media/                  # GIFs, photos, figures, demo video
    └── flowcharts/             # Flowcharts of AI-assisted code
```

---

## 12. Acknowledgments & References

**Built on**

- [NASA JPL Open Source Rover](https://github.com/nasa-jpl/open-source-rover) and [osr-rover-code](https://github.com/nasa-jpl/osr-rover-code) (Apache 2.0): rover design, kinematics, RoboClaw and servo drivers that our `src/rover_control/` files modify.
- [Stereolabs ZED SDK](https://www.stereolabs.com/docs) and [zed-ros2-wrapper](https://github.com/stereolabs/zed-ros2-wrapper): stereo depth, tracking and the ZED ROS 2 node.
- [ROS 2 Humble](https://docs.ros.org/en/humble/) and the `joy` package.
- NVIDIA Jetson Orin Nano and the NVIDIA DLI / Teaching Kit materials used in ME/EE 5990.
- [CloudCompare](https://www.cloudcompare.org/) for viewing maps.
- Dr. Alireza Fath and the ME/EE 5990 course staff, and UVM for the MARK rover prototype.

**References**

1. Stereolabs, *ZED SDK Spatial Mapping documentation*. https://www.stereolabs.com/docs/spatial-mapping (our baseline approach)
2. M. Labbé and F. Michaud, "RTAB-Map as an open-source lidar and visual SLAM library for large-scale and long-term online operation," *Journal of Field Robotics*, 36(2), 2019. https://doi.org/10.1002/rob.21831 (inspired our loop closure)
3. C. Campos, R. Elvira, J. J. Gómez Rodríguez, J. M. M. Montiel and J. D. Tardós, "ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM," *IEEE Transactions on Robotics*, 37(6), 2021. https://doi.org/10.1109/TRO.2021.3075644 · [code](https://github.com/UZ-SLAMLab/ORB_SLAM3) (tested on MARK)
4. T. Shan and B. Englot, "LeGO-LOAM: Lightweight and Ground-Optimized Lidar Odometry and Mapping on Variable Terrain," IROS 2018. https://github.com/RobustFieldAutonomyLab/LeGO-LOAM
5. C. Carter, A. Sanders, C. Farmer, *Programming Autonomous Robots with ROS2 and Python*, 2025 (course reading).

---

## 13. AI-Use Disclosure

We used **Claude** (Anthropic) in a limited, assistive role:

- Help debugging ROS 2, TF and performance issues (dropped point clouds, IMU gaps)
- Suggestions and cleanup on parts of the mapper and control code (`lean_mapper.py`, `mapper_final.py`, `control.py`)
- Formatting this README and producing the architecture diagram and flowcharts

The system design, hardware work, testing and drift-correction experiments were done by the team, and every AI suggestion was reviewed and tested on MARK before it was kept. Flowcharts of the code that had AI assistance:

| Code | Flowchart |
|---|---|
| `src/mapping/lean_mapper.py` | [lean_mapper_flowchart.png](docs/flowcharts/lean_mapper_flowchart.png) |
| `src/mapping/mapper_final.py` | [mapper_final_flowchart.png](docs/flowcharts/mapper_final_flowchart.png) |
| `src/rover_control/control.py` | [control_flowchart.png](docs/flowcharts/control_flowchart.png) |

---

## 14. License

Released under the [Apache License 2.0](LICENSE). Files in `src/rover_control/` are modified from NASA JPL's osr-rover-code, which is also Apache 2.0.

If you use this work, please cite:

```text
E. Fortin, O. Schulz, T. Meadows, S. Mason, "MARK: 3D Mapping Rover on an NVIDIA Jetson,"
ME/EE 5990 Edge AI and Robotics final project, University of Vermont, Fall 2026.
https://github.com/SamMmason/MARK-3D-Mapping-Rover
```
