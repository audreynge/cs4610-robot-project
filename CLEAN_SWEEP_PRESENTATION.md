# Clean Sweep presentation

## Clean Sweep

Clean Sweep is an indoor floor-litter collection project for Hello Robot Stretch. Its job is to find items such as cans, bottles, cups and crumpled paper, get the gripper into position, lift the item, check that the grasp worked, and put the litter in a tray or bin. The robot-tested workflow uses the onboard tray. A separate mission coordinates room-scale search and delivery to fixed bins using Nav2.

**Autonomous indoor litter collection with Hello Robot Stretch**

**Team:** Paarth, Weiyi, Audrey, Amy

---

## From floor to tray or bin

1. Start the driver and check sensors and motion readiness.
2. Sweep the head, detect litter, and confirm a target.
3. Park with the item on the right and measure it again.
4. Reach, grasp, lift, and check that the item is held.
5. Deposit it in the onboard tray or travel to a configured room bin.
6. Update the tracker, reset, and repeat.

---

## Hardware and motion control

| Component | Where it is used and why |
| --- | --- |
| Hello Robot Stretch mobile base | Turns and repositions the robot to put litter and bin openings on the right, where the arm can reach. Wheel odometry supplies short-term motion estimates. |
| Motorized head and Intel RealSense RGB-D camera | The head pans and tilts to search the floor. Color reveals candidate litter, aligned depth and camera intrinsics provide distance and 3D measurements. |
| Lift, telescoping arm, wrist and gripper | The lift sets grasp and drop height, the arm reaches sideways, and the gripper closes around objects. The standard gripper uses a side grasp. The dex wrist can point down for a top grasp and turn inward over the base tray. |
| Wrist RealSense camera on the dex-wrist setup | Provides a close-up view during final alignment, where a small error in the head estimate or arm position can cause a miss. Its depth can help locate objects the wrist model misses. |
| ROS 2 and `stretch_driver` | Connect sensors, perception, the mission and hardware. Joint-state feedback, effort readings and the `FollowJointTrajectory` action support motion and grasp checks. The driver switches between navigation and position control. |
| ROS TF | Relates camera, gripper, robot base, odometry and map coordinates. The robot can record where it saw an object and later express that position relative to its arm. |

---

## Vision, mapping, and mission software

| Component | Where it is used and why |
| --- | --- |
| YOLO26n detector and YOLO26n-cls classifier | The detector locates litter. The classifier labels each crop as bottle, can, cup, paper or other. Robot launch defaults use INT8 OpenVINO exports for the Intel NUC. PyTorch weights are available for laptop testing. |
| SLAM and localization | The room-scale workflow needs a map and a live estimate of the robot's pose in it. SLAM builds the room map during mapping. The deployment can reload that map and initialize localization for a mission. |
| Nav2 | Plans and executes travel to map poses for search, pickup and delivery. Obstacle sensing, costmaps, footprint and pose tolerances come from the deployed Nav2 setup. |
| Litter registry and mission controller | The registry associates observations with object IDs and tracks their state. The mission chooses which item to approach next, calls navigation and manipulation, and selects the destination bin. |

---

## Startup and room setup

On the robot, `run.sh` builds the ROS workspace and starts the required driver and camera processes when needed. For the local pickup demo, preflight checks include homing, run-stop, camera images and perception services. With `CLEAN_SWEEP_DEX_WRIST=1`, the runner also checks wrist-camera and detector availability. The mission independently checks for the Nav2 action, required perception services, a map-to-base transform and a fresh detection frame in `map` or `odom`. An empty frame is valid because the floor may be clear.

For a room-scale mission, bring up the robot's mapping or localization stack and Nav2 first. The deployment supplies search poses, a measured pickup standoff, a landfill pose and optionally a recycling pose. Bin poses specify the base's parking position and yaw. They must leave the bin on the arm side and within drop reach. Nav2's footprint should describe the robot with its arm retracted in travel or carry posture. Its final alignment also matters because manipulation expects the item within roughly 3 cm along the front-to-back axis of the arm.

---

## Scan the floor and find litter

1. The registry asks the head to sweep through downward-looking pan angles. It waits for camera frames taken after each head movement so the sweep uses the view at the new angle.
2. The detector takes synchronized color, aligned depth and camera info. It makes the color image upright for inference, finds bounding boxes and classifies the crops. The geometry pipeline uses depth and camera calibration to estimate the object's location, width and height. For clear or shiny objects with unreliable depth, a ray intersected with the expected floor plane can estimate position. Geometry checks reject implausible candidates.
3. TF puts valid detections into a stable frame. The detector publishes per-frame observations on `/litter/detections`. The registry associates nearby observations, updates the object's estimate and label, and exposes tracks on `/litter/objects` and visualization markers on `/litter/markers`.
4. Repeated observations promote an object from `SEEN` to `CONFIRMED`. The mission requests a fresh sweep, filters for confirmed items with valid coordinates and gripper-sized dimensions, and chooses the closest candidate by floor-plane distance. It marks that object `TARGETED`. If the scan returns nothing eligible, the mission travels to the next configured search pose and scans again.

---

## SLAM and Nav2 in the room mission

**Room-scale mission.** A litter point is where the item is. The navigation goal is where the robot needs to park. The mission computes a map pose offset from the litter and rotates it so the object ends up to the robot's right at the measured standoff. The relevant transform chain is `map → odom → base_link`. The map frame gives goals a stable room reference, odometry tracks local base motion, and `base_link` is the reference for gripper alignment.

The mission switches Stretch to navigation mode, sends the pose to Nav2's `NavigateToPose` action and waits for completion. It restores position mode for pickup. The project implements goal selection, side-on parking geometry and action handling. The repository leaves the SLAM implementation, localized maps, Nav2 bring-up, costmap configuration and room-specific poses to deployment. It gives no basis for naming a specific SLAM engine or claiming a particular LiDAR configuration.

---

## Local approach and close-range refinement

**Onboard-tray demo.** The local perception demo scans, chooses a nearby confirmed target and uses position-mode base rotations and translations to line up. It re-measures during the approach where possible. This workflow can run in `odom` without a room map. It does not get Nav2's obstacle-aware path planning.

Once close, `/litter/refine` points the head at the tracked ID and estimates its position and size again from new frames. The pickup controller transforms the result into the base frame and converts the perceived center and height to a grasp point. Refinement reduces positional error from the original distant view and from base motion.

---

## Reach and grasp with Stretch

- **Reach check.** Check the object's width, its side of the robot, fore/aft alignment and arm limits. If it cannot be reached, return a result the caller can use to reposition or skip the item.
- **Standard side grasp.** Open the gripper, lower the lift beside the object with contact limiting, then extend the arm around it.
- **Dex-wrist top grasp.** Extend over the object, open at the target and use gripper TF to correct drift. The wrist camera first looks for a nearby model detection and can fall back to a filtered depth blob. The controller applies calibrated fingertip offsets and can use arm extension and short base nudges to center the gripper. It looks again just above the object before lowering. If the running wrist camera never finds a match, pickup backs off before closing. The mission disables the initial base-alignment option. Small position-mode corrections in the top-grasp routine can still move the base.

---

## Verify the grasp and handle a miss

- **Lift and check.** Close, lift, and squeeze again so an object that slips during lifting is caught by the check. Finger position and effort provide physical evidence. With the dex wrist, camera evidence can help distinguish an item held up from one still on the floor. A clear finger-position indication can confirm a light item even when effort is small. A retry can put a possibly held item back down before reopening.
- **Result handling.** A success moves to a retracted carry posture. A clear miss or missing wrist target can trigger another refine-and-pick attempt. Motion failures and ambiguous grasps stop the room mission for inspection. The registry also exposes `/litter/verify_pickup` for checking whether a fresh head view still sees the object on the floor. The current mission uses the manipulation result and sets `PICKED` directly.

---

## Drop into the onboard tray

**Onboard tray.** The robot retracts and squeezes, then turns and tilts the dex wrist toward the mast above the tray on the base. It squeezes again, lowers to the configured tray height, opens, restores the wrist and checks the gripper. A single-item demo asks before dropping. The multi-item demo can drop a confirmed grasp automatically, mark the target in the registry, attempt to return to the starting pose, reset and scan again. It stops on an unconfirmed release, a pickup error or a declined uncertain grasp.

---

## Deliver to a room bin and sort litter

**Room bin.** The mission sends the robot to the chosen bin in carry posture. The configured sorting policy sends confidently labeled bottles, cans and paper to recycling. Cups, other and labels below 0.60 confidence go to landfill. Landfill is also the fallback when no recycling pose is supplied. The drop routine raises above the rim, reaches over the opening, verifies payload evidence, opens and checks for an empty gripper. The mission disables the standalone drop's backup move. It increments the delivered count only after a confirmed release and successful reset. The empty-gripper check establishes release evidence. Counting items actually in the bin requires observing the bin.

The room mission ends when it reaches its configured delivery count (default five), runs out of search poses and eligible items, or encounters a blocking failure such as a navigation error or unverified delivery.

---

## Run the demo or mission

| Entry point | What it exercises |
| --- | --- |
| `CLEAN_SWEEP_DEX_WRIST=1 ./run.sh --manipulation preflight` | Checks robot-side prerequisites without moving the joints. |
| `CLEAN_SWEEP_DEX_WRIST=1 ./run.sh --manipulation` | Single perception-guided pickup on the dex-wrist robot and an optional tray drop. |
| `CLEAN_SWEEP_DEX_WRIST=1 ./run.sh --manipulation pick 3` | Configured multi-item tray cycle. |
| `./run.sh --manipulation mission --params-file /absolute/path/to/mission.yaml` | Room mission after external mapping, localization and Nav2 bring-up. Set the dex-wrist option for that hardware. |
| `./run.sh --perception` | Laptop webcam demo for detection and classification. |
| `fake_head_camera`, `ground_truth_stub` | A synthetic RGB-D camera for checking perception wiring, or fixed scene objects for simulator integration with the camera pipeline bypassed. |

---

## What the project has verified

The December 4 Stretch 3 logs document perception-guided approach and grasp on robot 3134. Pick 24 reached the tray sequence but hit wrist Dynamixel communication errors, and pick 25 logged a driver startup failure. The latest tray re-squeeze change and the multi-item tray cycle lack hardware confirmation in the reviewed evidence. The checkout implements the room-scale mission, with no complete SLAM/Nav2-to-bin hardware run documented in the reviewed material. The README's detection, grasp and throughput figures are project targets.

- The checkout was fast-forwarded by 31 commits to `efef1c7`, matching `origin/main` when verified.
- The two local grasp-alignment changes were reconciled and left uncommitted. The original edits remain in Git's autostash.
- 193 tests passed across perception, manipulation, and training. The physical robot was outside the scope of that test run.

---

## Implementation and setup references

For the runnable setup and source details, see [project README](README.md), [robot notes](ROBOT_NOTES.md), [perception](src/clean_sweep_perception/README.md), [manipulation](src/clean_sweep_manipulation/README.md), [mission control](src/clean_sweep_manipulation/clean_sweep_manipulation/mission.py), [Nav2 adapter](src/clean_sweep_manipulation/clean_sweep_manipulation/navigation.py), and [training](training/README.md).
