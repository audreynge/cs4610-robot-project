# Running the integration mission on the robot

How to run `clean_sweep_integration`'s mission on the Stretch 3. It only runs on the robot:
it needs ROS 2, `stretch_driver`, and a localized Nav2.

## 1. Get the `integration` branch onto the robot

In a terminal on the robot, in the repo folder:

```bash
git status
```

If someone else has uncommitted changes there, ask them before switching branches. Then:

```bash
git fetch origin
git checkout integration
git pull origin integration
```

## 2. Build check

```bash
colcon build && source install/setup.bash
ros2 pkg executables clean_sweep_integration
```

Expected output: `clean_sweep_integration mission`. If the build fails, save the error.

## 3. Check that Nav2 and the map are up

Navigation has to be running and localized **before** the mission starts:

```bash
ros2 action list | grep navigate_to_pose
timeout 5 ros2 run tf2_ros tf2_echo map base_link
```

- The first command must print `/navigate_to_pose`.
- The second must print a `Translation`.

If either is missing, the mission stops at startup with "Nav2 action … is unavailable" or
"No map transform". That is a setup problem, not a mission bug.

## 4. Create `mission.yaml`

```bash
nano ~/mission.yaml
```

Paste this, fill in the measured values, and save (Ctrl+O, Enter, Ctrl+X):

```yaml
/**:
  ros__parameters:
    item_standoff: 0.30              # measured: base center to item on the arm side (m)
    landfill_pose: [0.0, 0.0, 0.0]   # measured bin [x, y, yaw] in the map
    search_poses: [0.0, 0.0, 0.0]    # spots to look from, x,y,yaw triples
    max_items: 1                     # start with ONE item
    navigation_timeout: 90.0
    max_grasp_tries: 3
    max_reparks: 2
```

Notes:
- Use decimals everywhere (`0.0`, not `0`).
- `recycling_pose: [x, y, yaw]` is optional. Without it, every item goes to landfill.
- The same file works for both missions.

## 5. Run

```bash
CLEAN_SWEEP_DEX_WRIST=1 ./run.sh --manipulation integration --params-file "$HOME/mission.yaml"
```

- `CLEAN_SWEEP_DEX_WRIST=1` is needed because this robot is a Stretch 3 with the dex wrist.
- `"$HOME/mission.yaml"` expands to the absolute path that ROS needs.
- To run the original mission instead, replace `integration` with `mission`. Nothing else changes.
- **Never run both missions at the same time.**

## 6. Stopping safely

- Keep the **runstop button** within reach for the first runs, and clear the area.
- Press **Ctrl+C once**, then wait a few seconds. The mission cancels the Nav2 goal,
  restores position mode, and prints its summary. Don't press it repeatedly.

## 7. After each run

The mission prints a summary like:

```
=== Mission DONE: 1 delivered, 0 skipped, 0 aborted, avg 42.0 s/item ===
  item 3 (can -> recycling): delivered, 1 grasps, 0 reparks, 42.0 s
```

- Copy it into the trial log.
- If it ends in `ABORT` or crashes, save the full terminal output; the `aborted:` line says why.

## Things to watch on the first run

- **Repark direction:** which way a positive `dx` moves the base. If a repark makes the
  alignment worse, the sign needs flipping.
- **Return home:** the robot should end back at its start pose, facing the same way. If it
  faces the wrong way, the quaternion order in `robot_pose` needs fixing.
- **Light items:** very light items (paper) may fail the drop's payload check and abort.