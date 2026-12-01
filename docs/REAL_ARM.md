# Real arm: measurements and the first run

The experiment runs on the real Gen3 + Robotiq 2F-140 with `"mode": "real"` in `gr_blocks/config/gr_blocks.json`.
Some values in the code are still from the simulation, so the measurements below come first. Send the results back;
they go into `gr_blocks_ros/arm/gripper.py` (gripper) and `gr_blocks_ros/experiment.py` (geometry).

## 0. Setup (every terminal)

```
cd ~/kinova-dev/ros_ws && colcon build --packages-select gr_blocks_ros --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source /opt/ros/jazzy/setup.bash; source ~/kinova-dev/ros_ws/install/setup.bash
export ROS_DOMAIN_ID=78 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
```
The launch reads the **installed** copy of `gr_blocks.json`: edit the one in the source folder, then rebuild.

`gr_blocks.json` keys for the real arm:

| Key | Value |
|---|---|
| `mode` | `"real"` |
| `robot_ip` | the arm's IP (default `192.168.1.10`) |
| `use_fake_hardware` | `true`: nothing physical moves (dry run). `false`: the arm moves |
| `use_internal_bus_gripper_comm` | `true` if the gripper is plugged into the wrist |
| `gripper_max_velocity`, `gripper_max_force` | percent of the Robotiq's maximum (measurement 2 sets the force) |
| `moveit`, `rviz` | as needed below |

Before connecting: initialise the gripper in the Kinova web app, keep the e-stop in reach, and nobody in the
workspace while the arm moves.

## Why the gripper needs measuring

The Kortex driver treats `finger_joint` as the Robotiq's percent closed × 0.81 (0.81 is the 2F-85's range, hard-coded
in `kortex_driver`, also upstream). The 2F-140 model (URDF) uses the real linkage angle, 0 to 0.7 rad. Two consequences:

1. **Commands.** To open the fingers to *x* mm we must know which driver value gives *x* mm. That is the table measured
   below (`gripper.DRIVER_TABLE`, a straight-line guess until then).
2. **What MoveIt sees.** In real mode, `joint_state_broadcaster` publishes on `/joint_state_broadcaster/joint_states`
   (raw driver values) and `finger_joint_relay` republishes `/joint_states` with `finger_joint` turned into the model
   angle of the same gap, so MoveIt, RViz and TF draw the fingers where they really are. It uses the same table.

## Measurement 1: driver value → finger gap

Arm connected, `"use_fake_hardware": false`, `"moveit": false` (nothing plans; the arm only holds its pose).
```
ros2 launch gr_blocks_ros gr_blocks.launch.py
```
In a second terminal, for each value `V` in 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8:
```
ros2 action send_goal /robotiq_gripper_controller/gripper_cmd control_msgs/action/ParallelGripperCommand "{command: {name: [finger_joint], position: [V]}}"
ros2 topic echo --once /joint_state_broadcaster/joint_states
```
Measure with a caliper the gap **between the two pads' contact surfaces** (inner faces of the finger pads), at the
middle of the pads. Write down `finger_joint` from the echo too (the value the driver reports; it may differ from V).

| V commanded | finger_joint reported | gap (mm) |
|---|---|---|
| 0.0 | | |
| 0.1 | | |
| ... | | |
| 0.8 | | |

## Measurement 2: grip on a printed cube

Same launch. Hold a printed 45 mm cube between the open pads (by hand, flat faces against the pads). Close past the
cube so the fingers stall on it:
```
ros2 action send_goal /robotiq_gripper_controller/gripper_cmd control_msgs/action/ParallelGripperCommand "{command: {name: [finger_joint], position: [0.7]}}"
ros2 topic echo --once /joint_state_broadcaster/joint_states
```
Then open again (position 0.3). Do this 3 times each at `gripper_max_force` 20, 50 and 100 (change the json, rebuild,
relaunch). For each: the reported `finger_joint` after the stall, whether the cube holds when you pull it gently, and
whether the cube is marked or squeezed.

| force % | finger_joint after stall (3 tries) | holds? | marks? |
|---|---|---|---|
| 20 | | | |
| 50 | | | |
| 100 | | | |

## Measurement 3: geometry

`base_link` is at the centre of the bottom of the arm's base; +x is the direction the arm reaches in its Home pose,
+y to the robot's left, +z up. The code assumes (from the sim world):

| What | Value in the code | Real value |
|---|---|---|
| Riser under the base: height | 0.058 m | |
| Riser footprint (x × y) | 0.20 × 0.20 m (a guess) | |
| Table top below the riser top | the riser stands on the table | |
| Table size (x × y) and centre in base_link | 1.5 × 1.0 m, centre at x = 0.5, y = 0 | |
| Anything else within ~1 m (walls, camera stand, ...) | none | |

The towers stand at x = 0.85 m from the base centre; column *c* (0 to 8, left to right as the robot sees it) is at
y = 0.09 × (4 − c) m: the starting towers in columns 3, 4, 5 at y = +0.09, 0, −0.09. On the real table these spots need
to be marked (tape or a printed mat); a cube off its spot by more than ~1 cm is likely to be knocked.

## Dry run (no arm motion)

After the numbers are in the code: `"use_fake_hardware": true`, `"moveit": true` (and `"rviz": true` to watch).
```
ros2 launch gr_blocks_ros gr_blocks.launch.py
python3 -m gr_blocks_ros.experiments.experiment
```
Every move you plan to make for real should pass here first. On fake hardware the fingers close past the cube (there is
no cube to stop them), so they sit more closed than on the real arm.

Fixed (2026-11-30): move `3 0` (top of the left tower to the table, tilted grasp) failed on fake hardware with
"straight line only 67% feasible": with the fingers at the cube width (45 mm) the pads' lower corners reached 0-0.5 mm into
the table as the cube was set down. A tilted grasp now holds the cube `TILT_GRASP_RAISE` (6 mm) above its centre
(`experiment.py`), which leaves 6-6.5 mm between the pads and the table at row 0.

## First real run

1. Lower the arm's speed and torque limits in the Kinova web app; e-stop in reach; nobody in the workspace.
2. `"use_fake_hardware": false`, `"moveit": true`, rebuild, launch, wait until the controllers are active
   (`ros2 control list_controllers`: joint_state_broadcaster, joint_trajectory_controller, robotiq_gripper_controller,
   fault_controller).
3. Start the experiment. At `r` it lists the starting towers and waits for Enter after you build them by hand.
4. One move first, a high one (e.g. `4 5`: top of the middle tower onto the right tower), then a table move (`3 0`).
5. If a move fails, the program clears a fault, releases the cube and returns to observe; check the cubes and
   rebuild the board by hand (and with `r`) if anything moved.
