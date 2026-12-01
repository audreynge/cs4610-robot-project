# Clean Sweep

[![Tests](https://github.com/audreynge/cs4610-robot-project/actions/workflows/test.yml/badge.svg)](https://github.com/audreynge/cs4610-robot-project/actions/workflows/test.yml)

Autonomous litter pickup with the Hello Robot Stretch.

**Team:** Paarth, Weiyi, Audrey, Amy

## Overview

Clean Sweep enables Stretch to search a room, detect common litter (cups, plastic bottles, drink cans, crumpled paper), pick each item up, and drop it into a trash can, all without human help. As a stretch goal, the robot sorts items into recycling and landfill bins based on the detected class.

## Approach

- **Perception (Audrey):** A single-class YOLO "litter" detector, trained on public datasets (TACO, an indoor-floor waste dataset, Drinking Waste and indoor negatives), finds litter in the head camera feed. A crop classifier then labels each item as bottle, can, cup, paper or other. RealSense depth, with a floor-plane fallback for clear or shiny objects, gives each item's 3D position and size.
- **Manipulation (Paarth):** Stretch rotates so the object is beside it, lowers the lift, extends the arm, and opens the gripper to fit the object's estimated size. Grasps are verified using gripper position and effort, and retried on failure.
- **Navigation (Oscar):** The room is mapped with SLAM, bin locations are marked, and Nav2 moves the robot between items and bins.
- **Integration (Amy):** A state machine coordinates the full loop: search → approach → grasp → verify → deliver.

Development starts in simulation (a single object at a known location) and incrementally adds detection, navigation, and multiple objects before moving to the real robot.

## Success Metrics

| Metric                          | Target                                       |
| ------------------------------- | -------------------------------------------- |
| Detection accuracy              | ≥ 85% (and low false positives on non-trash) |
| First-try grasp success         | ≥ 70%                                        |
| Task completion                 | ≥ 4 of 5 items binned within 10 minutes      |
| Sorting accuracy (stretch goal) | Recycling vs. landfill                       |

## Getting Started

### Quick start

You only need [uv](https://docs.astral.sh/uv/getting-started/installation/), not ROS. From the repo root:

```bash
./run.sh --perception   # live litter detection on your laptop's webcam (press q to quit)
./run.sh --test         # run every test suite (GitHub also runs this on every push)
./run.sh --all          # tests, then the webcam demo
```

- **Wrong camera:** add `--camera 1`.
- **Camera permission:** on macOS, allow camera access for your terminal in System Settings → Privacy & Security → Camera.
- **Models:** the trained models are in [`src/clean_sweep_perception/models`](src/clean_sweep_perception/models/README.md), so it runs straight after cloning. To try other models: `DETECTOR=path/to/detector.pt CLASSIFIER=path/to/classifier.pt ./run.sh --perception`.

To add your subsystem (e.g. `--navigation`), see the comment at the top of [`run.sh`](run.sh).

### On the robot

The robot runs ROS 2 natively, so it doesn't need Docker. On a Mac, use [`docker`](docker/README.md) instead.
Once, after cloning: `pip install -r src/clean_sweep_perception/requirements.txt`. `run.sh` starts the
driver and the head camera (the RealSense launch must publish depth aligned to color). Then:

```bash
./run.sh --manipulation              # pick the nearest litter perception has confirmed
./run.sh --manipulation joints       # move each joint, step by step
./run.sh --manipulation calibrate    # measure the gripper values
./run.sh --manipulation pick -p x:=0.0 -p y:=-0.55 -p width:=0.066 -p height:=0.12   # pick at a known spot
./run.sh --cameras                   # start driver, camera and perception, open rqt_image_view
```

Each run builds the workspace and starts `stretch_driver` in position mode if it isn't running.
A pick without coordinates also starts perception (logs in `/tmp/clean_sweep_*.log`), and
everything `run.sh` started is stopped when it exits. Options:
- `CLEAN_SWEEP_DEX_WRIST=1` for a dex wrist. This also starts the wrist (gripper) camera and a second
  detector on it, which the grasp uses to center over the object and to check it left the floor.
- `CLEAN_SWEEP_PLATFORM=sim` in simulation.
- `PERCEPTION_ARGS="output_frame:=odom"` if no map is running.

To run perception on its own: `ros2 launch clean_sweep_perception perception.launch.py`.

Before trusting either on the robot, check the robot-specific settings:
[perception](src/clean_sweep_perception/README.md#settings-to-check-on-the-real-robot) (camera rotation, topics, head action, scan angles)
and [manipulation](src/clean_sweep_manipulation/README.md#calibrate-before-trusting-a-grasp) (wrist, gripper, floor and bin values).

### Autonomous navigation and pickup

Bring up the Stretch driver and a localized Nav2 stack for the demo room before
starting the mission. Build or reload the room map with your robot's mapping
setup, initialize localization, and verify the `map → odom → base_link` transform
and `/navigate_to_pose` action. Configure Nav2's footprint for the retracted arm
and carry posture, enable obstacle sensing, and check its final pose tolerances
against manipulation's 3 cm fore/aft reach tolerance before attempting pickups.

Create a ROS parameter file for `clean_sweep_mission`. Supply the measured
`item_standoff` in meters from the base center to the object on its right, and
`landfill_pose` as `[x, y, yaw]` in the map (meters and radians). Park with the bin
on the arm side and within the configured drop reach. Optional parameters are
`recycling_pose` in the same format, `search_poses` as a flat list of map pose
triples, `max_items` (default 5), `navigation_timeout` (default 90 seconds), and
`nav_action` (default `navigate_to_pose`). Use decimal values for coordinates
and angles in YAML. Missing recycling pose routes all items to landfill.

```bash
./run.sh --manipulation mission --params-file /absolute/path/to/mission.yaml
```

The mission uses the registry behind `/litter/markers` and chooses the closest
grasp-sized target observed during a head sweep. It asks Nav2 to park with the
item beside the arm, switches the driver back to position mode, and refines the
detection before each arm-only attempt. After a verified grasp it retracts,
navigates to the selected bin, and drops without the demo's backup move.
When a sweep finds nothing it advances to the next configured search pose.
It skips failed grasps and stops on navigation or delivery errors.

Start with one item and one bin. Confirm localization, item alignment and bin
drop, then try an obstructed path, Ctrl-C during travel, and a multi-item run.
The map, footprint, bin poses, and deployment parameters must match the room
and Stretch hardware.

### Packages

ROS 2 packages live in `src/` (build with `colcon build` from the repo root).

- [`src/clean_sweep_interfaces`](src/clean_sweep_interfaces): shared messages (`LitterObject`, `LitterObjectArray`, `DetectLitter`)
- [`src/clean_sweep_perception`](src/clean_sweep_perception/README.md): perception nodes, including a ground-truth stub for simulation
- [`src/clean_sweep_manipulation`](src/clean_sweep_manipulation/README.md): lift, arm and gripper control, litter pick with grasp check and retry, and bin drop
- [`training`](training/README.md): dataset download and build tools, plus GPU training for the perception models
- [`docker`](docker/README.md): ROS 2 container (Humble or Jazzy) for building and running the packages

## Demo

Final demo: **December 9**
