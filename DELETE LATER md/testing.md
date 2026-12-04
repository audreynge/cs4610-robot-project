# Tests

[← back to index](README.md)

`./run.sh --test` runs all three suites with `uv`. None of them need ROS, a GPU or a robot, and
CI (`.github/workflows/test.yml`) runs the same command on every push and PR.

| Suite | Path | Run with |
|---|---|---|
| Perception | `src/clean_sweep_perception/test/` | pytest, pyyaml, numpy, opencv-python-headless; `PYTHONPATH=src/clean_sweep_perception` |
| Manipulation | `src/clean_sweep_manipulation/test/` | pytest, numpy; `PYTHONPATH=src/clean_sweep_manipulation` |
| Training | `training/tests/` | `uv run --group dev pytest` (offline) |

The tests do **not** cover ROS wiring: launch files, node parameters, message definitions or
topics. Check those in Docker (see [docker.md](docker.md)).

## Perception (`src/clean_sweep_perception/test/`)

| File | Checks |
|---|---|
| `synthetic_scene.py` | Helper, not tests: a synthetic head camera that renders exact depth for boxes (cuboids) on a floor, projects them to image boxes, and `can_at()` |
| `test_geometry.py` | Depth gives the correct center and size; a wall behind the object is ignored; floor-plane fallback without depth, including with a rotated camera; a box above the horizon is unplaceable; an object on a table is rejected; rejection reasons; every label has size limits; robustness to RealSense-like noise (with and without a wall) |
| `test_pipeline.py` | End-to-end with a stand-in detector and recording classifier: a sideways camera frame is detected upright and located; a detection on a table is rejected with its reason; empty frames; the upright image really is upright |
| `test_registry.py` | Repeated sightings confirm one object; distant observations become separate objects; two detections in one frame never merge; one-off false positives are forgotten; confirmed objects persist out of view; depth outweighs floor plane; label voting by confidence; consistently unsure labels keep low confidence; unknown labels become `other`; picked objects no longer absorb observations; `set_state` with an unknown id; `refine` drops the far estimate, absorbs duplicates and ignores a neighbour's detections |
| `test_head.py` | Pan and tilt straight ahead and down; the robot's right is negative pan; behind the robot uses the reachable equivalent angle; `pan_zero_heading` offset; tilt clamping; unreachable pan clamps to the nearest limit |
| `test_image_rotation.py` | A box found upright maps back to raw pixels for every rotation; `cw90` really turns clockwise; an unknown rotation raises |
| `test_fake_camera.py` | The raw frame is sideways and turns back upright; floor depth along the optical axis |
| `test_ros_conversions.py` | `rgb8` → BGR with row padding; `16UC1` is millimetres; `32FC1` NaN → 0; unsupported encodings raise; quaternion about z; matrix ↔ quaternion round trip |
| `test_sorting.py` | The bundled `bins.yaml` sorts confident labels; unsure labels fall back; every label must have a bin |
| `test_stub_scene.py` | The bundled `sim_objects.yaml` is valid; objects load; an empty file gives an empty scene in `map`; invalid objects are rejected (parametrized) |
| `test_evaluation.py` | Recall, precision, error and label accuracy; one-to-one closest-first matching; an empty scene with no detections scores perfectly |
| `test_webcam_demo.py` | Boxes are colored by bin and unsure labels fall back to landfill (skipped if `cv2` is missing) |

## Manipulation (`src/clean_sweep_manipulation/test/`)

| File | Checks |
|---|---|
| `test_geometry.py` | `wrap_angle`; identity and 90° z quaternions; `transform_point`; base rotation puts the object on the arm side (an object ahead needs +90°); `plan_reach`, basic and clamped; gripper width and the holding check; `check_reach`; `grasp_height` |
| `test_pick_logic.py` | Runs the full pick and drop against `FakeIO`, a small kinematic fake Stretch whose gripper holds the object only if the grasp center really reaches it (the `calibrated` fixture sets the gripper numbers). Covers: success at the right spot in both modes; side grasp lowers before extending and top grasp the reverse; lowering uses a contact threshold; a missed grasp retries wider, then gives up; a slip on lift counts as failure; `TOO_LARGE` doesn't move; `NEEDS_REPOSITION` when not beside the arm; converting from the `map` frame; a missing TF gives `ERROR`; `align_base` turns and then picks; the drop confirms release with a closed gripper; a stuck object is detected |

## Training (`training/tests/`)

| File | Checks |
|---|---|
| `conftest.py` | Helpers: `make_image()` (with optional EXIF orientation) and `make_source()` |
| `test_config.py` | The mapping resolves listed categories, then the default; an unmapped category with no default is an error; unknown targets are rejected; the bundled `datasets.yaml` loads; **classes match perception's `LITTER_LABELS`**; a classification format is rejected for detector sources |
| `test_adapters.py` | COCO maps categories, drops ignored boxes and clips; multiple COCO annotation files; YOLO normalized boxes and skipped unlabeled images; VOC reads objects, and an unmapped VOC category raises; LabelMe uses the image file name and normalizes corners; negatives have no boxes; folders give full-image boxes and skip ignored categories |
| `test_builders.py` | The detector build writes single-class labels and reports problems (missing, mismatch, empty); the classifier build crops only class boxes |
| `test_pipeline.py` | The split is deterministic and roughly proportional; `image_size` applies EXIF; `same_aspect` allows resizing but not rotation; the output dir refuses a foreign directory and wipes its own |
| `test_detection_metrics.py` | IoU; each ground truth matches only the best-scoring prediction; a perfect detector has AP 1; AP with a false positive ranked first; threshold stats and false alarms |
| `test_download.py` | COCO negative selection (indoor, no litter-like objects); zip path traversal rejected; TACO orientation fixes (keep the rotated frame when annotations used it, keep the raw frame when they ignored EXIF, full-res only strips rotation, small unrotated files left untouched) |
