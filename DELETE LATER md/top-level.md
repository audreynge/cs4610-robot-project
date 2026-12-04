# Top-level files

[← back to index](README.md)

## `README.md`

The project's front page. It covers:

- **Overview and approach** for each subsystem (perception, manipulation, navigation, integration)
  and who owns it.
- **Success metrics:** detection accuracy ≥ 85% with few false positives, first-try grasp
  success ≥ 70%, at least 4 of 5 items binned within 10 minutes, and recycling vs. landfill sorting
  as a stretch goal.
- **Quick start** (needs only `uv`): `./run.sh --perception`, `--test`, `--all`.
- **On the robot:** the `./run.sh --manipulation` modes and environment options
  (`CLEAN_SWEEP_DEX_WRIST`, `CLEAN_SWEEP_PLATFORM`, `PERCEPTION_ARGS`).
- **Packages:** links to each package README.
- A CI badge for the `Tests` workflow.

## `AGENTS.md`

Working rules for people and AI coding agents. Key points:

- Macs have **no ROS**. Use the Docker setup for anything ROS (building, running nodes,
  checking topics). Don't install ROS on the host, and don't skip a ROS check because ROS is
  missing.
- The robot (Stretch 2) runs ROS natively. The distro (Humble or Jazzy) isn't confirmed, so code
  must work on both.
- **Gotchas:**
  - Rebuild the image after any change in `src/`, because the image copies the source at build time.
  - INT8 OpenVINO models are very slow in ARM Docker (about 6 s/frame). Pass the `.pt` models there.
  - `ros2 param get` can report "Node not found" while the detector is busy on a frame. Retry it.
  - Never run two copies of the same node.
  - Docker on macOS can't reach the robot over DDS and can't use the webcam.
- **Checking changes:** unit tests cover the ROS-free core. For changes to launch files,
  `setup.py`, parameters or messages, rebuild the image and run the affected node in Docker,
  using `fake_head_camera` if it needs camera input.
- **Models:** the trained models are committed. Keep the `_openvino_model` folder suffix. Training
  happens on Kaggle.

## `CLAUDE.md`

A single line, `@AGENTS.md`, so Claude Code loads the same instructions as `AGENTS.md`.

## `run.sh`

The single entry point. It is Bash with `set -euo pipefail` and always runs from the repo root.

| Flag | Function | What it does |
|---|---|---|
| `--test` | `run_test` | Runs the three pytest suites through `uv run --with ...`: perception (with `PYTHONPATH=src/clean_sweep_perception`), manipulation, then `training` (`uv run --group dev pytest`). No ROS needed. |
| `--perception [opts]` | `run_perception` | Checks that the models exist, then runs `clean_sweep_perception.webcam_demo` with Ultralytics. Extra options such as `--camera 1` are passed through. The `DETECTOR` and `CLASSIFIER` environment variables override the model paths. |
| `--all` | | `--test` then `--perception` |
| `--manipulation [mode] [-p k:=v ...]` | `run_manipulation` | Robot only. Runs `colcon build`, sources `install/setup.bash`, starts `stretch_driver` in position mode if it isn't running, then runs a manipulation script. |
| `-h`, `--help` | `usage` | Prints the comment header |

Manipulation modes map to scripts: `pick` → `demo_pick` (the default), `joints` →
`demo_arm_gripper`, `calibrate` → `calibrate_gripper`. If `pick` is given no `-p` coordinates, it
also starts the perception launch (warning if `/camera/color/image_raw` is missing) and passes
`-p source:=perception`.

Helpers:

- `start_unless_running <node> <log> <cmd...>` starts a command under `setsid` in its own process
  group, logs to `/tmp/clean_sweep_<log>.log`, and waits up to 30 s for the node to appear.
- `stop_started`, run by `trap ... EXIT`, sends SIGTERM to every process group it started, which
  also stops the nodes a launch file started.

To add a subsystem, write a `run_<name>` function and add the flag to the `case` statement.

## `.gitignore`

It ignores Python caches and virtualenvs, colcon's `build/`, `install/` and `log/`, and in
`training/` the downloaded and built data (`training/data/`), training outputs (`training/runs/`)
and pretrained weights and logs (`training/*.pt`, `training/*.log`).

## `.github/workflows/test.yml`

The GitHub Actions workflow `Tests`. It runs on every push and pull request on `ubuntu-latest`
with a 15-minute timeout. The steps are checkout, `astral-sh/setup-uv` with caching, and
`./run.sh --test`. It needs no ROS, GPU or robot.

## `.vscode/settings.json` (untracked)

A local editor setting that points the CMake extension at `src/clean_sweep_interfaces`. It uses an
absolute path on one machine, so it isn't meant to be shared.
