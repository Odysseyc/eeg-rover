# Live EEG-replay driving (sim or rover)

Hold arrow keys for what you *intend*; every 2 s a real subject's decoder turns that into a decoded label
(sometimes wrong), and the car follows it through direct control or shared autonomy.

```
intent_keyboard -> /bci/intended -> eeg_replay -> /eeg/intent -> bci_drive -> /cmd_vel -> sim car or rover
   (arrow keys)                      (subject N)    (labels)       (mode)
```
`/eeg/intent` is the interface the EEG team's real classifier will publish (forward / reverse / left / right),
so it can replace `eeg_replay` without changing anything else.

## Run
```bash
cd ~/eeg-rover/laptop/ros2_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch mujoco_car_sim bci.launch.py                          # sim, shared autonomy, subject 4
ros2 launch mujoco_car_sim bci.launch.py mode:=direct             # same subject, no help
ros2 launch mujoco_car_sim bci.launch.py subject:=2 seed:=-1      # weaker decoder, random obstacles
ros2 launch mujoco_car_sim bci.launch.py target:=rover            # real rover (needs rover.launch on the Jetson)
```
Click the MuJoCo window first (it gives the keyboard focus). **Hold Space to stop** at any time.
The terminal shows each decision: `intended forward -> decoded reverse MISREAD`.

| Argument | Default | Meaning |
|---|---|---|
| `target` | `sim` | `sim` or `rover` |
| `mode` | `shared` | `direct`, `shared`, `intent_only`, `safety_only` |
| `subject` | `4` | which Graz 2a subject's decoder to replay (1-9) |
| `period` | `2.0` | seconds between EEG decisions |
| `obstacles`, `seed` | `40`, `3` | sim obstacle count and layout (`-1` = random) |
| `rover_host` | `192.168.0.149` | Jetson IP |

## On the real rover
- Jetson: `roslaunch eeg_rover_base rover.launch`; laptop: `ros2 launch mujoco_car_sim bci.launch.py target:=rover`.
- The sim window becomes a preview (no obstacles) and gives the keyboard focus.
- No lidar on the rover yet, so shared autonomy runs only its intent filter there; the safety filter is off.
  Use an open space, keep the speed cap (0.6 m/s), and keep Space and the rover's watchdog in mind.
- Commands for "left" / "right" mean drive forward while steering, so leave room to turn.
