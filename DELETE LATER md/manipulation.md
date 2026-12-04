# `src/clean_sweep_manipulation`: arm, gripper, pick and drop

[← back to index](README.md)

An `ament_python` package (maintainer: Paarth). It controls Stretch's lift, telescoping arm,
wrist and gripper, and provides the two calls the state machine needs: **`pick_litter`** and
**`drop_in_bin`**. It supports the Stretch 2 standard gripper (side grasp, the default) and a dex
wrist (top grasp).

```
litter/refine ──LitterObject──► pick_litter() ──result dict──► state machine ──► litter/verify_pickup
                                     │
                                     └─ FollowJointTrajectory, /stretch/joint_states, TF ──► stretch_driver
```

## Package files

| File | Purpose |
|---|---|
| `README.md` | Interface table, result codes, what navigation must provide, how a pick works, calibration steps, what has and hasn't been tested |
| `package.xml` | Deps: `rclpy`, `clean_sweep_interfaces`, `control_msgs`, `trajectory_msgs`, `action_msgs`, `sensor_msgs`, `std_srvs`, `tf2_ros`, `python3-numpy` |
| `setup.py` | Console scripts `demo_arm_gripper`, `calibrate_gripper`, `demo_pick` |
| `setup.cfg` | Script install dir |
| `resource/clean_sweep_manipulation` | Empty ament marker |

## Modules (`clean_sweep_manipulation/`)

### `config.py`: every tunable value
- Environment switches: `CLEAN_SWEEP_PLATFORM` (`real` or `sim`, default `real`) picks the gripper
  numbers. `CLEAN_SWEEP_DEX_WRIST` (`0` or `1`) sets `GRASP_MODE` to `side` or `top`.
- ROS names: `/stretch_controller/follow_joint_trajectory`, `/stretch/joint_states`,
  `/switch_to_position_mode`, `/switch_to_navigation_mode`, `/stow_the_robot`.
- Joint names: `joint_lift`, `wrist_extension`, `joint_wrist_yaw`/`pitch`/`roll`,
  `gripper_aperture` (command) and `joint_gripper_finger_left` (read back), head joints, and
  `translate_mobile_base`/`rotate_mobile_base`. `ARM_SEGMENTS` are the arm joints summed when
  `wrist_extension` isn't reported.
- Limits: lift 0 to 1.10 m, arm 0 to 0.52 m. Frames: `base_link` and `link_grasp_center`.
- Poses: `SAFE_LIFT = 0.60`. `WRIST_GRASP_POSE` points straight out, or down on a dex wrist.
- Grasping: `GRASP_HEIGHT_FRACTION 0.5`, `GRASP_MIN_HEIGHT 0.015`, `GRASP_Z_OFFSET 0`,
  `GRASP_WIDTH_MARGIN 0.02`, `REACH_X_TOLERANCE 0.03`, `LIFT_CONTACT_EFFORT 30`, `DEFAULT_RETRIES 2`.
- `GRIPPER_BY_PLATFORM`: open 0.09, closed −0.03, min_open 0.03, max_open 0.09,
  `empty_closed_finger`, `holding_tolerance` 0.03, and `min_holding_effort` (0 turns the effort
  check off).
- Drop: `BIN_DROP_LIFT 0.80`, `BIN_DROP_ARM 0.25`.
- Every value marked `CALIBRATE` is a starting guess.

### `geometry.py`: pure math (no ROS)
Frame: `base_link` has x forward, y left and z up. The arm extends toward **−y** (the robot's right).
- `wrap_angle`, `quat_to_matrix`, `transform_point`.
- `base_rotation_to_put_object_on_arm_side(xy)` = `atan2(y, x) + π/2`.
- `point_after_base_rotation` and `point_after_base_translation`: where a fixed point appears after
  the base moves.
- `plan_reach(obj, grasp_center, arm, lift, ...)` returns `drive_x`, `arm_ext`, `lift` and
  `clamped`.
- `gripper_open_width` is the width plus the margin, clamped.
- `is_holding_object` passes only if **both** checks pass: the finger stopped more than the
  tolerance above its empty-closed value, and the effort is at least the minimum (when enabled).
- `check_reach` returns `ok`, `dx`, `side_dist` and `reason`. It fails if the object is on the
  wrong side, behind the gripper, beyond full extension, or not lined up along x.
- `grasp_height(floor_z, h, ...)` is `floor_z + max(h·fraction, min) + offset`.

### `stretch_control.py`: all pick and drop logic (no ROS)
`StretchControl(io)` talks to the robot only through an `io` object (the fake in tests, or
`RosStretchIO`). The `io` must provide `move`, `joint`, `joint_names`, `lookup`, `switch_mode`,
`stow`, `sleep` and `log`.

- Result codes: `SUCCESS`, `GRASP_FAILED`, `NEEDS_REPOSITION`, `TOO_LARGE`, `ERROR`.
- Single motions: `set_lift`, `lower_lift_until_contact` (sends an effort contact threshold),
  `set_arm`, `retract_arm`, `wrist_grasp_pose`, `open_gripper(width)`, `close_gripper`,
  `set_head`, `rotate_base`, `drive_base`, `stow`, `travel_pose`.
- Reading state: `lift_height`, `arm_extension`, `gripper_finger`, `grasp_center_in_base`,
  `to_base_frame(point, frame)`.
- `pick_litter(litter, retries, align_base)` converts the message's position into `base_link`
  (returning `ERROR` if there is no TF), then calls `pick_object_at`.
- `pick_object_at(floor_point, width, height, ...)`:
  1. If the object is too wide, return `TOO_LARGE` without moving.
  2. Switch to position mode and the travel pose.
  3. Aim at the grasp height. Optionally `align_base_to_object` (rotate, then drive).
  4. `check_object_reachable`; if it fails, return `NEEDS_REPOSITION` with `reach["dx"]`.
  5. Open to width + 2 cm. **Side grasp:** lower until contact, then extend. **Top grasp:**
     extend, then lower.
  6. Close, check, lift to `SAFE_LIFT`, check again (catches slips). If holding, retract and
     return `SUCCESS`.
  7. Otherwise open, retract, widen by 1 cm and retry. After every attempt fails, return
     `GRASP_FAILED`.
- `drop_in_bin(lift, arm)`: raise, extend, open, retract, then **close** and check that the gripper
  is empty (only closed fingers can tell). Returns `released`.

### `robot_io.py`: the ROS 2 side
- `RosStretchIO(node, callback_group)` holds a `FollowJointTrajectory` action client, a
  joint-states subscription, `Trigger` clients for mode switches and stow, and a TF buffer.
  `move()` sends a single-point trajectory, adds per-joint `effort` contact thresholds if given,
  and checks status and error code. `lookup()` returns ((t), (q)) or None.
  `wait_until_ready()` waits for the action server and the first joint state.
- `make_robot(node_name)` is the standalone setup: it initializes rclpy, spins a
  `MultiThreadedExecutor` in a daemon thread, registers a clean shutdown with `atexit` (avoiding an
  abort on exit), waits for the driver, and returns a `StretchControl` with `.node` and `.shutdown`
  attached.
- Inside another node: `StretchControl(RosStretchIO(node, reentrant_group))`, running on a
  multi-threaded executor.

### Scripts
| Script | What it does |
|---|---|
| `demo_arm_gripper.py` | Steps through lift, arm, wrist, gripper, grasp-center printout, retract, lowering until contact, and the travel pose, pressing Enter between steps. The grasp-center numbers tell navigation where to park. |
| `calibrate_gripper.py` | Closes the gripper on nothing, then on an object you hold between the fingers, and prints `empty_closed_finger`, `holding_tolerance` (half the difference) and `min_holding_effort` to paste into `config.py`. Repeat with a can, a cup and a paper ball, and keep the smallest values. |
| `demo_pick.py` | `-p source:=perception` picks the nearest CONFIRMED object from `litter/detect`. Otherwise it uses manual `x, y, z, width, height, frame` parameters. `align_base` defaults to true here. It can then test the bin drop. |

## What manipulation needs from navigation

Park with the object on the **arm side (−y)**, lined up with the arm within 3 cm along x, and
within full reach (up to 0.52 m of extension beyond the retracted grasp center). Park the same way
for the bin. Until navigation does the final approach, `align_base=True` makes the pick turn and
drive the base itself.

## Status (from the package README)

It has been built on Humble and run against a fake `stretch_driver`. It has not yet run on the
real robot, the MuJoCo sim, Jazzy, or with `demo_pick -p source:=perception`.
