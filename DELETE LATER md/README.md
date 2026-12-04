# Clean Sweep: repository guide

This folder describes every file in the repo: what it is for, what is in it, and how the parts
connect. It adds to the READMEs inside each package and does not replace them; those stay the
place for run instructions.

Clean Sweep makes a Hello Robot Stretch 2 find litter on the floor (bottles, cans, cups, crumpled
paper), pick each item up and drop it in a bin. As a stretch goal it sorts items into recycling and
landfill. Final demo: December 9.

## Pages

| Page | Covers |
|---|---|
| [top-level.md](top-level.md) | Root files: `README.md`, `AGENTS.md`, `CLAUDE.md`, `run.sh`, `.gitignore`, CI workflow, `.vscode/` |
| [docker.md](docker.md) | `docker/`: the ROS 2 container image (Humble or Jazzy) |
| [interfaces.md](interfaces.md) | `src/clean_sweep_interfaces`: the shared ROS messages and services |
| [perception.md](perception.md) | `src/clean_sweep_perception`: detection, 3D localization, tracking, head control, models |
| [manipulation.md](manipulation.md) | `src/clean_sweep_manipulation`: lift, arm, gripper, pick with retry, bin drop |
| [training.md](training.md) | `training/`: dataset download and build, GPU and Kaggle training, evaluation |
| [testing.md](testing.md) | Every test file and what it checks |

## Repository tree

```
cs4610-robot-project/
├── README.md                 project overview, quick start, robot run steps
├── AGENTS.md                 build/run/check rules for people and AI agents
├── CLAUDE.md                 one line: includes AGENTS.md
├── run.sh                    single entry point: --test, --perception, --manipulation, --all
├── .gitignore
├── .github/workflows/test.yml    CI: runs ./run.sh --test on every push and PR
├── .vscode/settings.json     local editor setting (untracked)
├── docker/                   ROS 2 container
│   ├── README.md
│   ├── compose.yaml
│   └── ros/{Dockerfile, entrypoint.sh}
├── src/                      ROS 2 colcon workspace
│   ├── clean_sweep_interfaces/   msg/ and srv/ definitions (ament_cmake)
│   ├── clean_sweep_perception/   perception nodes + ROS-free core logic (ament_python)
│   │   ├── clean_sweep_perception/   Python modules
│   │   ├── config/               bins.yaml, sim_objects.yaml
│   │   ├── launch/               perception, litter_detector, ground_truth_stub
│   │   ├── models/               trained detector + classifier (.pt and INT8 OpenVINO)
│   │   └── test/                 pytest suite (no ROS)
│   └── clean_sweep_manipulation/ arm/gripper control + pick/drop (ament_python)
│       ├── clean_sweep_manipulation/
│       └── test/
├── training/                 dataset tools + training (standalone uv project, no ROS)
│   ├── clean_sweep_data/     download, adapt, build, evaluate
│   ├── configs/              Ultralytics train settings
│   ├── datasets.yaml         source → class mapping
│   ├── kaggle/               Kaggle GPU training kernel
│   └── tests/
└── DELETE LATER md/          this folder
```

## How the pieces fit together

```
                         training/  (offline, on a GPU or Kaggle)
                              │  produces detector.pt / classifier.pt (+ INT8 exports)
                              ▼
 head camera ──► litter_detector ──litter/detections──► litter_registry ──litter/objects──► state machine
 (RealSense)     (per frame: detect,                    (track ids, confirm,               (integration,
                  classify, localize, check)             sort into bins, move head)         not yet in repo)
                                                              ▲   │ services: scan, refine,
                                                              │   │ set_state, verify_pickup
                                                              │   ▼
                                                     clean_sweep_manipulation
                                                     pick_litter() / drop_in_bin()
                                                              │
                                                              ▼
                                                       stretch_driver (FollowJointTrajectory)
```

The planned loop for the state machine is: `litter/scan` → choose the nearest `CONFIRMED`
object → `litter/set_state TARGETED` → navigate beside it → `litter/refine` → `pick_litter` →
`litter/verify_pickup` → navigate to the bin → `drop_in_bin`. On failure it calls
`set_state FAILED` and moves on.

## Team and ownership (from the root README)

| Area | Owner | Status in this repo |
|---|---|---|
| Perception | Audrey | Implemented: `src/clean_sweep_perception`, `training/` |
| Manipulation | Paarth | Implemented: `src/clean_sweep_manipulation` |
| Navigation (SLAM, Nav2, bin locations) | Oscar | Not in the repo yet |
| Integration (state machine) | Amy | Not in the repo yet |

## Design conventions used throughout

- **Core logic is ROS-free.** Geometry, the pipeline, the registry, sorting, pick logic and dataset
  tools import no ROS packages, so `./run.sh --test` runs on any laptop and in CI. Only the
  `*_node.py` files, `head_controller.py` and `robot_io.py` touch `rclpy`.
- **Each default lives in one place**, for example `PARAMETER_DEFAULTS` in
  `litter_detector_node.py`, `RegistryParams` in `registry.py`, `DEFAULT_CONFIDENCE` in
  `models.py`, and every manipulation number in `config.py`.
- **The code runs on Humble and Jazzy.** The robot's distro isn't confirmed, so the code uses
  plain `rclpy` and no `hello_helpers`.
- **Dev Macs have no ROS.** Anything that needs ROS runs in the Docker image. The robot runs ROS
  natively.

## Binary and generated files

| Path | Size | Notes |
|---|---|---|
| `src/clean_sweep_perception/models/detector.pt` | 5.4 MB | YOLO26n, 1 class `litter`, 640 px |
| `src/clean_sweep_perception/models/classifier.pt` | 3.2 MB | YOLO26n-cls, 5 classes, 224 px |
| `.../detector_int8_openvino_model/best.{xml,bin}` | 2.5 MB bin | INT8 OpenVINO export for the robot's Intel NUC |
| `.../classifier_int8_openvino_model/best.{xml,bin}` | 1.6 MB bin | INT8 OpenVINO export |
| `training/uv.lock` | n/a | uv lockfile for the training project |
| `*/resource/<package>` | empty | ament index marker files that ROS 2 Python packages need |

These are ignored and must never be committed: `training/data/`, `training/runs/`,
`training/*.pt`, `training/*.log`, and colcon's `build/`, `install/` and `log/`.
