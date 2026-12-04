# `src/clean_sweep_perception`: litter detection, localization and tracking

[← back to index](README.md)

An `ament_python` package. It finds litter in the Stretch head camera, places each item in 3D,
tracks items across frames with stable ids, sorts them into bins, and offers the services the
state machine calls.

```
raw head image (sideways) ─► rotate upright ─► YOLO detector ─► crops ─► YOLO classifier
     ─► boxes mapped back to raw pixels ─► 3D localization (depth, else floor plane)
     ─► sanity checks (on the floor? plausible size?) ─► litter/detections
     ─► registry (match, confirm, vote labels) ─► litter/objects + services
```

## Package files

| File | Purpose |
|---|---|
| `README.md` | Team interface table, run instructions, robot settings to check, validation steps |
| `package.xml` | Runtime deps: `rclpy`, `launch_ros`, `message_filters`, `tf2_ros`, `control_msgs`, `visualization_msgs`, `python3-yaml`, `python3-numpy`, and others. Ultralytics and OpenVINO come from pip. |
| `setup.py` | Installs `config/*.yaml`, `launch/*.launch.py`, `models/*.pt` and each `models/*_openvino_model/` folder. Defines 6 console scripts (below). |
| `setup.cfg` | Installs scripts to `lib/clean_sweep_perception` so `ros2 run` finds them |
| `requirements.txt` | `ultralytics>=8.4,<8.5`, `openvino>=2025.0`, `numpy<2` (Humble is built against NumPy 1.x). Install CPU torch first. |
| `resource/clean_sweep_perception` | Empty ament index marker |

### Executables (`setup.py` entry points)

| `ros2 run clean_sweep_perception ...` | Module |
|---|---|
| `litter_detector` | `litter_detector_node.py` |
| `litter_registry` | `litter_registry_node.py` |
| `ground_truth_stub` | `ground_truth_stub_node.py` |
| `fake_head_camera` | `fake_head_camera_node.py` |
| `evaluate_perception` | `evaluate_node.py` |
| `benchmark_perception` | `benchmark.py` |

## `config/`

| File | Contents |
|---|---|
| `bins.yaml` | Label → bin: `bottle`, `can` and `paper` go to `recycling`; `cup` (usually plastic-lined) and `other` go to `landfill`. `min_confidence: 0.6`: anything less confident goes to `fallback: landfill`, so a misread never contaminates recycling. |
| `sim_objects.yaml` | The ground-truth scene for the stub: one `can` at `[1.0, 0.5, 0.06]` in `map`, 0.066 m wide and 0.12 m tall. The same format is used for evaluation truth files. |

## `launch/`

| File | Starts |
|---|---|
| `perception.launch.py` | The full stack. Includes `litter_detector.launch.py` and starts `litter_registry`, sharing one `output_frame` argument (default `map`; use `odom` without a map). |
| `litter_detector.launch.py` | The detector only. Every key in `PARAMETER_DEFAULTS` becomes a launch argument with the same default, except the models, which default to the bundled **INT8 OpenVINO** folders. List parameters are parsed from YAML text. |
| `ground_truth_stub.launch.py` | The stub, with `objects_file` (default `config/sim_objects.yaml`) |

## `models/`

| File | What |
|---|---|
| `detector.pt` | One-class `litter` detector, YOLO26n at 640 px (for laptops and Macs) |
| `detector_int8_openvino_model/` | The same detector as INT8 OpenVINO (`best.xml`, `best.bin`, `metadata.yaml`), the launch default for the robot's Intel NUC |
| `classifier.pt` | Crop classifier, YOLO26n-cls at 224 px; classes `bottle, can, cup, other, paper` |
| `classifier_int8_openvino_model/` | The same classifier as INT8 OpenVINO |
| `README.md` | Provenance and scores |

Both were trained on 2026-11-10 on a Kaggle T4, the detector as the `detector_all` run. The
metadata says Ultralytics 8.4.208. Test scores at conf 0.35: detector TACO AP50 0.51 (recall
0.43), Indoor Waste AP50 0.98 (recall 0.96); classifier top-1 accuracy 0.77. Keep the
`_openvino_model` suffix, which Ultralytics uses to pick the backend. The models are AGPL-3.0
(Ultralytics).

## Python modules (`clean_sweep_perception/`)

ROS-free modules are marked **(no ROS)** and are unit-tested.

### Core pipeline

| Module | What it does |
|---|---|
| `pipeline.py` **(no ROS)** | `LitterPerception.process(color, depth, camera, camera_to_base)` returns a `FrameResult` with `accepted` (detection, localization) pairs, `rejected` (detection, reason) pairs, and the upright image. `detect_and_label()` is the 2D half (used by the webcam demo). Crops are padded 10% to match the classifier dataset build. `Detector` and `Classifier` are Protocols, so tests can pass stand-ins. |
| `models.py` | `YoloDetector` and `YoloClassifier` wrap Ultralytics `YOLO` (`.pt` or OpenVINO folder) and check the model's task. The detector uses `agnostic_nms=True` and can keep only some COCO classes (`class_names`). `DEFAULT_CONFIDENCE = 0.35`. Ultralytics is imported only when a model is created. |
| `image_rotation.py` **(no ROS)** | The head camera is mounted sideways. `ROTATIONS = {none, cw90, 180, ccw90}`. `rotate_upright()` turns the raw image upright, and `box_to_raw()` maps a box from upright pixels back to raw pixels (needed because the intrinsics are for the raw image). |
| `geometry.py` **(no ROS)** | `CameraModel` (pinhole), `Transform` (camera → base), `Box`, `Localization` (position, width, height, bottom, depth_valid), and `LocalizerParams`. `localize()` tries **depth** first: deproject pixels in a shrunken box, drop the floor, keep the *nearest surface* by horizontal range (so a wall behind the object is ignored), and fit a PCA-aligned extent. If that fails it uses the **floor plane**: cast rays through the box edge midpoints, take the edge that meets the floor nearest the robot as the contact edge, and get height from the opposite edge. It returns `None` if the box is above the horizon. |
| `checks.py` **(no ROS)** | `rejection_reason()` rejects: lowest point more than 5 cm above the floor ("not on the floor"), width under 1.5 cm, or larger than the per-class `SIZE_LIMITS` (for example a can is at most 15 × 25 cm). |
| `labels.py` **(no ROS)** | `LITTER_LABELS = ("bottle", "can", "cup", "paper", "other")`. Must match `classes` in `training/datasets.yaml` (a test checks this). |
| `sorting.py` **(no ROS)** | `BinRules.from_yaml()` checks that every label has a bin. `bin_for(label, confidence)` returns the fallback bin when confidence is below the threshold. |

### Tracking

| Module | What it does |
|---|---|
| `registry.py` **(no ROS)** | `State` IntEnum (mirrors the message constants), `Observation`, `TrackedObject`, `RegistryParams` (match radius 0.15 m, 3 sightings to confirm, forget unconfirmed after 10 s, depth weight 1.0 vs. floor-plane weight 0.3, weight capped at 10), and `LitterRegistry`. `update()` matches each observation to the nearest object within the radius (one-to-one per frame, skipping PICKED objects), or creates a new one. Merging is a weighted average. Labels are decided by summed classifier confidence; `label_confidence` is the mean confidence × the vote share, so split or unsure votes stay low. `refine()` restarts an object's estimate from close-range observations, ignores ones nearer to an older neighbour, and absorbs duplicates created during the close look. |

### ROS nodes

| Module | Node | What it does |
|---|---|---|
| `litter_detector_node.py` | `litter_detector` | Time-synchronizes color, depth and camera info (`ApproximateTimeSynchronizer`, slop 0.1 s). Limits itself to `max_rate` (3 Hz). Looks up camera → `base_link` and `base_link` → `output_frame` at the image timestamp (the TF listener has its own thread). Runs the pipeline and publishes `litter/detections` (state SEEN, id 0), plus `litter/debug_image` when it has a subscriber. `PARAMETER_DEFAULTS` is the single source of defaults. |
| `litter_registry_node.py` | `litter_registry` | Subscribes to `litter/detections` and publishes `litter/objects` (2 Hz) and `litter/markers` (RViz cylinders and text, colored by state). Serves `litter/detect`, `litter/set_state`, `litter/scan` (pans the head through `scan_pans` at `scan_tilt`, waiting `dwell` at each, then returns confirmed objects), `litter/refine` and `litter/verify_pickup` (looks at the object; if nothing is within `verify_radius` 0.12 m it marks the object PICKED). Look-based services need at least `min_frames` detector frames. A head lock allows one head-moving request at a time. It runs on a `MultiThreadedExecutor` with 8 threads, because the services block while the head moves. |
| `head_controller.py` | (helper) | `HeadController.move(pan, tilt)` sends a blocking `FollowJointTrajectory` goal for `joint_head_pan` and `joint_head_tilt`. It checks both the goal status and the error code, because `error_code` defaults to SUCCESSFUL. |
| `head.py` **(no ROS)** | (helper) | `look_at_angles(target, head_origin, pan_zero_heading)` returns pan and tilt clamped to `HeadLimits` (pan −4.04 to 1.73, tilt −1.53 to 0.79 rad). It picks the reachable ±2π equivalent of the pan angle. |
| `ground_truth_stub_node.py` | `ground_truth_stub` | For simulation. Publishes `litter/objects` and serves `litter/detect` from a YAML scene. All objects are CONFIRMED with confidence 1.0. It can replace the whole stack without changing any consumer. |
| `fake_head_camera_node.py` | `fake_head_camera` | Publishes a photo as the head camera would: a sideways raw RGB image, flat-floor 16UC1 depth, camera info, and static TF `map → base_link → camera_color_optical_frame`. Parameters: `image`, `image_rotation`, `camera_height` (1.2 m), `camera_pitch_deg` (45), `rate` (5 Hz). |
| `evaluate_node.py` | `evaluate_perception` | Reads `truth_file`, waits for one `litter/objects` message, counts CONFIRMED, TARGETED and FAILED objects, and prints the `evaluation.py` report. |

### Tools and helpers

| Module | What it does |
|---|---|
| `fake_camera.py` **(no ROS)** | `head_camera_pose()`, `camera_for()` (D435 color HFOV 69°), `floor_depth()`, and `fake_frame()`, which turns an upright photo into a (raw, depth, intrinsics, pose) frame. Used by `fake_head_camera` and the tests. |
| `evaluation.py` **(no ROS)** | `evaluate(truth, detected, radius=0.25)` greedily matches closest pairs one-to-one, horizontally. The `EvaluationReport` has `recall`, `precision`, `mean_error`, `label_accuracy` and `summary()`. |
| `stub_scene.py` **(no ROS)** | `load_stub_scene()` loads and validates the YAML scene format (label in `LITTER_LABELS`, position `[x, y, z]`, positive size). |
| `ros_conversions.py` **(no ROS)** | `image_to_numpy()` handles `rgb8`/`bgr8` → BGR, `16UC1`/`mono16` mm → m, and `32FC1` (NaN → 0), respecting the row `step`. Also quaternion ↔ matrix and `transform_from_tf()`. It avoids `cv_bridge` on purpose, because its NumPy ABI breaks when ML packages upgrade NumPy. |
| `debug_view.py` | `draw_debug()` draws accepted boxes in green (label, confidence, width, "(no depth)") and rejected boxes in red with the reason. |
| `webcam_demo.py` | Live webcam demo with no ROS and no depth (`./run.sh --perception`). Boxes are colored by bin: blue for recycling, grey for landfill, green when unlabeled. Options: `--detector`, `--classifier`, `--confidence`, `--camera`, `--bins`. Press `q` to quit. |
| `benchmark.py` | `benchmark_perception` reports mean and p95 ms for the detector and classifier, and frames/s, using `--images` or random frames. Meant for the NUC; the target is about 2+ frames/s. |

## Settings to check on the real robot

`image_rotation` (`cw90`), the camera topics (aligned depth must be enabled), `head_action`
(`/stretch_controller/follow_joint_trajectory`), `pan_zero_heading` (0.0), and `scan_pans`
(`[-2.4, -1.6, -0.8, 0.0, 0.8]`) with `scan_tilt` (−0.75). All are tested in software but not yet on
hardware.
