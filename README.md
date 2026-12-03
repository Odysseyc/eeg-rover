# EEG Rover

Driving a mobile robot with a non-invasive brain-computer interface. A motor-imagery EEG classifier
(built by teammates) produces coarse, noisy intent (left / right / forward / backward). This project turns
that intent into safe, useful motion, with a **shared-autonomy** layer in between: the user supplies intent,
the robot supplies safety and detail. Target applications are assistive mobility, e.g. brain-controlled wheelchairs.

## Architecture

```
Laptop / Windows                                          Rover (Jetson Orin Nano, ROS 1)
EEG classifier ─┐                                         rosbridge (websocket :9090)
Keyboard ───────┼─> /cmd_vel ─> rover_bridge ══Wi-Fi══>     │
Xbox controller ┘     │          (ROS 2)                    └─> rover_base ─> steering servo (Feather)
 (tools/, Windows)    └─> MuJoCo sim (same /cmd_vel)              │  watchdog  └─> drive motor (VESC)
                                                                  └─> /rover/battery, /rover/speed
```
Everything that decides *what* to do runs on the laptop. The rover only executes `/cmd_vel`
(speed in m/s, yaw rate in rad/s) and stops itself if commands stop for 0.5 s.
The simulator accepts the same `/cmd_vel`, so anything developed in sim drives the real rover unchanged.

## Repo layout

| Path | Runs on | What |
|---|---|---|
| `rover/` | Jetson (ROS 1 Noetic) | `eeg_rover_base` package: driver, watchdog, calibration (`config/rover.yaml`), browser camera stream |
| `laptop/ros2_ws/src/mujoco_car_sim` | Laptop (ROS 2 Humble, WSL) | MuJoCo sim, keyboard teleop, `rover_bridge`, and the live EEG-replay pipeline (`bci.launch.py`) |
| `eeg/` | Laptop (Python venv) | Motor-imagery classifiers on BCI Competition IV 2a; replay banks for the sim |
| `experiments/` | Laptop | Simulated EEG driving experiment: direct control vs. shared autonomy, with results |
| `tools/xbox_teleop.py` | Windows | Xbox controller driving, no ROS needed |
| `firmware/feather` | Steering board | Servo firmware (reference copy) |
| `docs/` | | Hardware, calibration, and the proposed EEG interface |

## Quick start

**Rover** (over SSH; rover on a box for first runs):
```bash
roslaunch eeg_rover_base rover.launch
```
**Xbox controller** (Windows PowerShell):
```powershell
py tools\xbox_teleop.py --host <jetson-ip>
```
**Keyboard + sim preview** (Ubuntu / WSL):
```bash
ros2 launch mujoco_car_sim rover.launch.py rover_host:=<jetson-ip>
```
**EEG replay (sim or rover), see `docs/bci_pipeline.md`:**
```bash
ros2 launch mujoco_car_sim bci.launch.py mode:=shared subject:=4
```
**Simulation only:**
```bash
ros2 launch mujoco_car_sim sim.launch.py rviz:=true
```
One-time setup for each machine is in `docs/hardware.md`.

## Roadmap
- [x] MuJoCo simulation (Ackermann car, PID wheel control, camera / lidar / IMU, procedural obstacles)
- [x] Rover driver with working reverse, correct steering direction, ramping and watchdog
- [x] Remote driving from laptop and Xbox controller (left stick, E-stop); onboard camera stream
- [x] Baseline classifiers on BCI Competition IV 2a (`eeg/`): CSP + LDA 62.2%, Riemannian 67.1% (chance 25%)
- [x] EEG replay + shared autonomy (intent filter, lidar safety filter), live in sim and on the rover
- [x] Simulated experiment (`experiments/`): shared autonomy cut collisions from 5.8 to 0.1 per trial
- [ ] Calibrate the rover (`docs/calibration.md`)
- [ ] Obstacle sensing on the real rover (camera depth or a small lidar) so the safety filter can run there
- [ ] Closed-loop tests with the real EEG classifier (`/eeg/intent`)

## Credits
The rover hardware and its original drivers come from Yunxin Fan's Diffusion-SAFE experiments
([labicon/HRMotion-RestrictedView](https://github.com/labicon/HRMotion-RestrictedView)). `rover_base.py` is a
rewrite of her `ros2feather.py` and `ros2vesc.py` (same serial protocols and speed conversion), and
`firmware/feather/code.py` is her steering firmware. Her repo has no license, so keep this repo private
unless she agrees otherwise.
