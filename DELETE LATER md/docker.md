# `docker/`: ROS 2 container

[← back to index](README.md)

Builds every package in `src/` into a ROS 2 image so it runs the same on any machine and on either
distro. Its main use is on dev Macs, which have no ROS.

## Files

### `docker/README.md`
Usage notes: how to build (Humble by default, or `ROS_DISTRO=jazzy`), run a launch file, and open
a shell. Networking: host networking works fully on an **Ubuntu** host (set `ROS_DOMAIN_ID` to
the robot's), but on **macOS** Docker runs in a VM, so DDS discovery with the robot is unreliable.
It also covers running natively with `colcon build` when ROS is installed.

### `docker/compose.yaml`
One service, `ros`:
- Built from the repo root (`context: ..`) with `docker/ros/Dockerfile`.
- Build arg `ROS_DISTRO` (default `humble`). The image is tagged `clean-sweep-ros:<distro>`.
- `network_mode: host` and `ipc: host`, so DDS reaches other ROS processes.
- Passes `ROS_DOMAIN_ID` through (default `0`).

### `docker/ros/Dockerfile`
Layers are ordered so that editing code only reruns the last steps:

1. `FROM ros:${ROS_DISTRO}-ros-base`, with workdir `/ws`.
2. Copies only the three `package.xml` files, then `rosdep install` (a slow layer that stays
   cached).
3. Installs pip, `libgl1` and `libglib2.0-0` (OpenCV runtime), **CPU-only** PyTorch (the robot has
   no GPU, and the CUDA wheels would add gigabytes), then `src/clean_sweep_perception/requirements.txt`.
   It uses `PIP_BREAK_SYSTEM_PACKAGES=1` for Ubuntu 24.04 (Jazzy) and pins `packaging>=24.2` so
   colcon's Python builds work after torch upgrades setuptools.
4. `COPY src/ src/` and `colcon build`.
5. The entrypoint is `entrypoint.sh`, and the default command is `bash`.

### `docker/ros/entrypoint.sh`
Sources `/opt/ros/$ROS_DISTRO/setup.bash` and `/ws/install/setup.bash`, then runs `exec "$@"`.

## Common commands

```bash
docker compose -f docker/compose.yaml build                       # after ANY change in src/
docker compose -f docker/compose.yaml run --rm -T ros <command>
docker compose -f docker/compose.yaml run --rm ros bash           # interactive
ROS_DISTRO=jazzy docker compose -f docker/compose.yaml build
```

In Docker on a Mac, pass the `.pt` models to the perception launch:
`detector_model:=/ws/install/clean_sweep_perception/share/clean_sweep_perception/models/detector.pt`.
